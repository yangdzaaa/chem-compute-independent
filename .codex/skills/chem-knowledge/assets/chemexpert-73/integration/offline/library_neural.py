"""Offline multilingual retrieval and cross-encoder scoring. Models are pinned inert ONNX data."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any

from .library_store import embedding_matrix, first_passage, normalized, sha

REVISION = "e5-small-int8-v1.96"
FILES = {
    "encoder": (
        "model_qint8_avx512_vnni.onnx",
        "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    ),
    "reranker": (
        "model_quint8_avx2.onnx",
        "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
        "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
    ),
}


def model_root(db: sqlite3.Connection) -> Path | None:
    settings = dict(db.execute("SELECT * FROM config"))
    if settings.get("encoder") != REVISION:
        return None
    configured = os.getenv("CHEM_COMPUTE_KNOWLEDGE_MODELS")
    name = configured or settings.get("model_directory")
    if name:
        root = Path(name)
        if root.is_absolute() and not str(root).startswith(("\\\\", "//")) and root.is_dir():
            return root
        if configured:
            return None
    # A transported snapshot can name a directory on the original machine.
    local = Path.home() / ".local/share/chem-compute/knowledge-models" / REVISION
    return local if local.is_dir() else None


@lru_cache(maxsize=2)
def _load(root: Path, role: str) -> tuple[Any, Any]:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    file, model_sha, tok_sha = FILES[role]
    tokenizer = root / role / "tokenizer.json"
    path = root / role / "onnx" / file
    if sha(path) != model_sha or sha(tokenizer) != tok_sha:
        raise ValueError("retrieval model hash mismatch: " + role)
    adapter = Tokenizer.from_file(str(tokenizer))
    adapter.enable_padding(pad_id=adapter.token_to_id("<pad>"), pad_token="<pad>")
    adapter.enable_truncation(max_length=96 if role == "encoder" else 160)
    settings = ort.SessionOptions()
    budget = os.environ.get("OMP_NUM_THREADS", "4")
    settings.intra_op_num_threads = int(budget) if budget in {"1", "2", "3"} else 4
    settings.inter_op_num_threads = 1
    settings.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(
        str(path), sess_options=settings, providers=["CPUExecutionProvider"]
    )
    return adapter, session


def _forward(root: Path, role: str, batch: list) -> tuple[Any, Any]:
    import numpy as np

    tok, session = _load(root, role)
    enc = tok.encode_batch(batch)
    fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
    data = {
        entry.name: np.asarray([getattr(item, fields[entry.name]) for item in enc], dtype=np.int64)
        for entry in session.get_inputs()
    }
    return session.run(None, data)[0], data["attention_mask"]


def encode(root: Path, documents: list[str], *, query: bool = False) -> Any:
    import numpy as np

    prefix = "query: " if query else "passage: "
    states, mask = _forward(root, "encoder", [prefix + normalized(s) for s in documents])
    weights = mask.astype(np.float32)
    values = np.einsum("bth,bt->bh", states, weights)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if values.shape != (len(documents), 384) or not np.isfinite(norms).all() or (norms <= 1e-10).any():
        raise ValueError("invalid encoder result")
    values /= norms
    return values.astype("<f4")


def rerank(root: Path, query: str, texts: list[str]) -> list[float]:
    if not texts:
        return []
    import numpy as np

    logits, _ = _forward(root, "reranker", [(normalized(query), normalized(s)) for s in texts])
    if logits.shape != (len(texts), 1) or not np.isfinite(logits).all():
        raise ValueError("invalid reranker result")
    return logits[:, 0].tolist()


def lead(db: sqlite3.Connection, row: sqlite3.Row) -> str:
    body = first_passage(db, row["rid"])[1]
    if row["kind"] == "paper" and len(body) < len(row["title"]) + 60:
        nxt = db.execute(
            """SELECT p.body FROM spans s JOIN passages p ON p.rowid=s.seq
                            WHERE s.rid=? AND s.part=1""",
            (row["rid"],),
        ).fetchone()
        if nxt:
            return nxt[0]
    return body


def text_for(row: sqlite3.Row, body: str) -> str:
    meta = json.loads(row["meta"])
    topic = meta.get("topic") or meta.get("engine") or row["subject"]
    title = row["title"]
    if row["kind"] in ("method", "review", "diagnostic", "curve", "structure", "reaction"):
        topic += " " + row["tags"][:90]
    if row["kind"] == "paper":
        topic += " " + meta.get("document_type", "")
    return " ".join((title[:260] + " " + topic + " " + body[:900]).split())


def create_table(db: sqlite3.Connection) -> None:
    db.execute(
        "CREATE TABLE IF NOT EXISTS dense(fp TEXT PRIMARY KEY,embedding BLOB NOT NULL) WITHOUT ROWID"
    )


def add_documents(db: sqlite3.Connection, root: Path, items: list[tuple[str, str]]) -> None:
    vectors = encode(root, [t for _, t in items])
    db.executemany(
        "INSERT OR REPLACE INTO dense VALUES(?,?)",
        ((key, v.tobytes()) for (key, _), v in zip(items, vectors, strict=True)),
    )


def index_new(db: sqlite3.Connection, rid: int) -> None:
    root = model_root(db)
    if root is None:
        return
    row = db.execute("SELECT * FROM records WHERE rid=?", (rid,)).fetchone()
    if row["kind"] == "attachment" or row["state"] != "available":
        return
    try:
        add_documents(db, root, [(row["fp"], text_for(row, lead(db, row)))])
    except ImportError:
        return


def nearest(
    db: sqlite3.Connection,
    root: Path,
    query: str,
    where: str,
    args: list,
    cap: int,
    *,
    domain: bool = False,
) -> dict[int, float]:
    import numpy as np

    vector = encode(root, [query], query=True)[0]
    if domain:
        checksum = dict(db.execute("SELECT * FROM config")).get("projection")
        if not checksum:
            raise ValueError("domain projection unavailable or requires retraining")
        weight = db.execute(
            "SELECT weights FROM domain_encoder WHERE encoder=?", (REVISION,)
        ).fetchone()
        if not weight or hashlib.sha256(weight[0]).hexdigest() != checksum:
            raise ValueError("invalid domain projection")
        vector = np.einsum(
            "i,ij->j", vector, np.frombuffer(weight[0], dtype="<f4").reshape(384, 384)
        )
        vector /= max(float(np.linalg.norm(vector)), 1e-10)
    rows = db.execute(
        f"""SELECT r.rid,d.embedding FROM current r JOIN dense d ON r.fp=d.fp
        WHERE {where} ORDER BY r.rid""",
        args,
    ).fetchall()
    if not rows:
        return {}
    array = embedding_matrix(rows, 384)
    values = np.einsum("ij,j->i", array, vector)
    if not np.isfinite(values).all():
        raise ValueError("non-finite embedding similarity")
    top = np.argsort(-values, kind="stable")[:cap]
    return {rows[i][0]: float(values[i]) for i in top}


def configure(db: sqlite3.Connection, model_dir: Path) -> None:
    create_table(db)
    db.execute("CREATE INDEX IF NOT EXISTS record_fp ON records(fp)")
    db.executemany(
        "INSERT OR REPLACE INTO config VALUES(?,?)",
        [
            ("encoder", REVISION),
            ("model_directory", str(model_dir.resolve())),
            ("reranker", "mmarco-mMiniLMv2-L12-H384-v1-int8"),
        ],
    )


def rebuild_vectors(old: sqlite3.Connection, db: sqlite3.Connection) -> None:
    """Retain matching fingerprints and only encode changed records during full refresh."""
    if not old.execute("SELECT 1 FROM sqlite_master WHERE name='dense'").fetchone():
        return
    settings = dict(old.execute("SELECT * FROM config"))
    if settings.get("encoder") != REVISION:
        return
    root = model_root(old)
    if not root:
        raise ValueError("set CHEM_COMPUTE_KNOWLEDGE_MODELS to retain the active neural index")
    configure(db, root)
    if settings.get("projection"):
        db.execute(
            "CREATE TABLE IF NOT EXISTS domain_encoder(encoder TEXT PRIMARY KEY,weights BLOB,metrics TEXT)"
        )
        db.executemany(
            "INSERT INTO domain_encoder VALUES(?,?,?)", old.execute("SELECT * FROM domain_encoder")
        )
        db.execute("INSERT INTO config VALUES('projection',?)", (settings["projection"],))
    db.executemany(
        "INSERT OR IGNORE INTO dense SELECT ?,? WHERE EXISTS (SELECT 1 FROM records WHERE fp=?)",
        ((k, v, k) for k, v in old.execute("SELECT * FROM dense")),
    )
    batch = []
    for row in db.execute("""SELECT r.* FROM records r LEFT JOIN dense d USING(fp)
                WHERE r.kind!='attachment' AND r.state='available' AND d.fp IS NULL"""):
        batch.append((row["fp"], text_for(row, lead(db, row))))
        if len(batch) == 48:
            add_documents(db, root, batch)
            batch = []
    if batch:
        add_documents(db, root, batch)
