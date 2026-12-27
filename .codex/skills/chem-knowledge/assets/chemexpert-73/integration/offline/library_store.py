"""Local reference catalogue. All engines share the same cited records and passages."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Iterator
from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

VERSION = 2
INDEX = "integration/library.sqlite3"
KINDS = (
    "all",
    "review",
    "paper",
    "manual",
    "method",
    "reaction",
    "structure",
    "dataset",
    "case",
    "diagnostic",
    "curve",
    "question",
    "test",
    "correction",
    "reference",
    "attachment",
)
SUBJECTS = (
    "计算理论",
    "分子量化",
    "周期 DFT",
    "结构建模",
    "电催化理论",
    "电催化反应",
    "分子动力学",
    "反应动力学",
    "电子结构",
    "实验电化学",
    "机器学习",
    "机器学习势",
    "科学分析",
    "计算工作流",
    "故障诊断",
    "科研方法",
)
LEVELS = ("待整理", "文件已核验", "已初筛", "AI 原文复核", "数值复算吻合", "专家审阅记录")
STATES = ("available", "held", "rejected")
ALIASES = {
    "硝酸盐还原": "NO3RR",
    "析氢": "HER",
    "析氧": "OER",
    "氧还原": "ORR",
    "二氧化碳还原": "CO2RR",
    "氮还原": "NRR",
    "尿素氧化": "UOR",
    "分子动力学": "molecular dynamics",
    "扩散": "diffusion",
    "未收敛": "unconverged",
    "法拉第效率": "Faradaic efficiency",
    "过电位": "overpotential",
    "电子收敛": "EDIFF",
    "离子收敛": "EDIFFG",
    "数据泄漏": "data leakage",
    "塔菲尔": "Tafel",
    "虚频": "imaginary",
    "吸附能": "adsorption energy",
    "参比电极": "reference electrode",
    "恒电位": "constant potential",
    "恒电势": "constant potential",
    "恒化学势": "constant chemical potential",
    "大正则": "grand canonical",
    "巨正则": "grand canonical",
    "氢电极": "hydrogen electrode",
    "计算氢电极": "computational hydrogen electrode",
    "电催化": "electrocatalysis",
    "双电层": "double layer",
    "表面电荷": "surface charge",
    "功函数": "work function",
    "偶极修正": "dipole correction",
    "电位": "potential",
    "阻抗谱": "impedance spectra",
    "阻抗": "impedance",
    "反应级数": "reaction order",
    "速率控制度": "degree of rate control",
    "速率常数": "rate constants",
    "微观动力学": "microkinetic",
    "覆盖度": "coverage",
    "详细平衡": "detailed balance",
    "稳态": "steady state",
    "活化能": "activation energy",
    "过渡态": "transition state",
    "自由能": "free energy",
    "势垒": "barrier",
    "隐式溶剂": "implicit solvent",
    "恒温器": "thermostat",
    "均方位移": "MSD",
    "径向分布函数": "radial distribution function",
    "电荷": "charge",
    "振动频率": "frequencies",
    "机器学习势": "interatomic potentials",
    "微调": "fine tuning",
    "主动学习": "active learning",
    "交叉验证": "cross validation",
    "特征选择": "feature selection",
    "特征重要性": "feature importance",
    "声子": "phonon",
    "收敛": "convergence",
    "电荷密度": "charge density",
    "表面建模": "slab",
    "氧析出": "OER",
    "氢析出": "HER",
    "过渡态搜索": "NEB",
    "力收敛": "EDIFFG",
    "电子结构": "electronic structure",
    "一氧化氮": "NO",
    "铜": "Cu",
    "频率": "frequency",
    "电极电势": "electrode potential",
    "可重复性": "reproducibility",
}
CJK = re.compile(r"[\u3400-\u9fff]")
TOKEN = r"(?u)\b\w\w+\b"


def normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def tokenize(text: str) -> str:
    return CJK.sub(lambda m: " " + m[0] + " ", normalized(text))


def terms(text: str) -> str:
    return normalized(text) + " " + " ".join(a for cn, a in ALIASES.items() if cn in text)


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def packed(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


_reader_root: ContextVar[Path | None] = ContextVar("reader_root", default=None)


@contextmanager
def reader_root(root: Path) -> Iterator[None]:
    """Pin nested reader calls without redirecting other users of this process."""
    token = _reader_root.set(root.resolve())
    try:
        yield
    finally:
        _reader_root.reset(token)


def library_root() -> Path:
    if root := _reader_root.get():
        return root
    configured = os.environ.get("CHEM_COMPUTE_KNOWLEDGE_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def index_only(root: Path) -> bool:
    """An explicitly detached SQLite copy has no locally verified source tree."""
    return (root / "integration" / "INDEX_ONLY").is_file()


def require_source_tree(root: Path) -> None:
    if index_only(root):
        raise ValueError("index-only database is read-only. Use the complete source library")


def local(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError("missing local knowledge file inside the configured library")
    return path


@contextmanager
def maintenance(root: Path) -> Iterator[None]:
    """Serialize administrative writes across processes, including index replacement."""
    require_source_tree(root)
    lock = (root / "integration" / "maintenance.sqlite3").resolve()
    if not lock.is_relative_to(root):
        raise ValueError("invalid maintenance directory")
    with closing(sqlite3.connect(lock, timeout=5)) as db:
        try:
            db.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise ValueError("library maintenance already in progress") from exc
        yield


@contextmanager
def connect(root: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    if write:
        require_source_tree(root)
    path = local(root, INDEX)
    try:
        with closing(
            sqlite3.connect(
                path.as_uri() + ("?mode=rw" if write else "?mode=ro"), timeout=15, uri=True
            )
        ) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA trusted_schema=OFF")
            if not write:
                db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if db.execute("PRAGMA user_version").fetchone()[0] != VERSION:
                raise ValueError("incompatible knowledge index, rebuild the library")
            yield db
            if write:
                db.commit()
    except sqlite3.Error as exc:
        raise ValueError(f"local knowledge database error: {exc}") from exc


def schema(db: sqlite3.Connection) -> None:
    db.execute(f"PRAGMA user_version={VERSION}")
    db.executescript("""
    CREATE TABLE records(
      rid INTEGER PRIMARY KEY,id TEXT NOT NULL,kind TEXT NOT NULL,title TEXT NOT NULL,
      subject TEXT NOT NULL,source TEXT NOT NULL,doi TEXT NOT NULL,asset TEXT NOT NULL,
      level INTEGER NOT NULL,state TEXT NOT NULL,meta TEXT NOT NULL,
      tags TEXT NOT NULL,fp TEXT NOT NULL,revision INTEGER NOT NULL,active INTEGER DEFAULT 1,
      decision TEXT,UNIQUE(id,fp));
    CREATE UNIQUE INDEX live ON records(id) WHERE active=1;
    CREATE INDEX works ON records(doi);
    CREATE INDEX digests ON records(asset);
    CREATE INDEX groups ON records(source);
    CREATE INDEX browse ON records(active,state,kind,subject,level);
    CREATE VIEW current AS SELECT *,
       CASE WHEN json_extract(decision,'$.verdict')='approve' THEN 5 ELSE level END AS grade,
       coalesce(json_extract(decision,'$.state'),state) AS visibility
       FROM records WHERE active=1;
    CREATE TABLE aliases(source TEXT,rid INTEGER,PRIMARY KEY(source,rid));
    CREATE TABLE links(rid INTEGER,target TEXT,relation TEXT, PRIMARY KEY(rid,target,relation));
    CREATE INDEX inbound ON links(target);
    CREATE VIRTUAL TABLE passages USING fts5(identifier,title,tags,body,rid UNINDEXED,locator UNINDEXED,
        tokenize='unicode61');
    INSERT INTO passages(passages,rank) VALUES('rank','bm25(20,10,5,1,0,0)');
    CREATE TABLE spans(rid INTEGER,part INTEGER,seq INTEGER PRIMARY KEY,UNIQUE(rid,part));
    CREATE TABLE model(token TEXT PRIMARY KEY,weights BLOB);
    CREATE TABLE vectors(rid INTEGER PRIMARY KEY,embedding BLOB);
    CREATE TABLE config(key TEXT PRIMARY KEY,value TEXT);
    CREATE TABLE history(seq INTEGER PRIMARY KEY,created TEXT,action TEXT,payload TEXT);
    CREATE TABLE assets(file TEXT PRIMARY KEY,sha256 TEXT,bytes INTEGER);
    """)


def chunks(text: str, size: int = 3600) -> Iterator[str]:
    text = text.strip()
    while len(text) > size:
        end = max(text.rfind("\n", size // 2, size), text.rfind(". ", size // 2, size))
        end = end + 1 if end > 0 else size
        yield text[:end]
        text = text[end:].lstrip()
    if text:
        yield text


def materialize(db: sqlite3.Connection, item: dict[str, Any], revision: int = 0) -> int:
    """Insert a complete version. One canonical document can have many ranked passages."""
    uid = item["id"]
    kind = uid.split(":", 1)[0]
    meta = item["meta"]
    subject = item["subject"]
    title = item["title"]
    if kind not in KINDS[1:] or subject not in SUBJECTS or not title.strip():
        raise ValueError(f"invalid catalogue record {uid}")
    tags = item.get("tags", "")
    body = item["parts"]
    if not body:
        raise ValueError(f"no searchable text for {uid}")
    rid = db.execute(
        """INSERT INTO records(id,kind,title,subject,source,doi,asset,level,state,meta,tags,fp,revision)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) RETURNING rid""",
        (
            uid,
            kind,
            title,
            subject,
            meta.get("source_id", uid),
            meta.get("doi", "").lower(),
            meta.get("member_sha256") or meta["sha256"],
            item.get("level", 1),
            item.get("state", "available"),
            packed(meta),
            tags,
            digest(packed(item)),
            revision,
        ),
    ).fetchone()[0]
    db.executemany(
        "INSERT OR IGNORE INTO links VALUES(?,?,?)",
        ((rid, k, v) for k, v in item.get("links", []) if k != uid),
    )
    aliases = {
        entry["id"] for entry in meta.get("aliases", []) if entry["id"] != meta.get("source_id")
    }
    db.executemany("INSERT INTO aliases VALUES(?,?)", ((name, rid) for name in aliases))
    label = tokenize(
        " ".join(sorted(aliases))
        + " "
        + f"{tags} {subject} {meta.get('doi', '')} {meta.get('source_id', '')}"
    )
    head = tokenize(title)
    for part, (loc, text) in enumerate(body):
        seq = db.execute(
            "INSERT INTO passages VALUES(?,?,?,?,?,?)",
            (uid, head, label, normalized(text), rid, loc),
        ).lastrowid
        db.execute("INSERT INTO spans VALUES(?,?,?)", (rid, part, seq))
    return int(rid)


def description(title: str, tags: str, body: str) -> str:
    return terms(f"{title} {title} {tags} {body[:1400]}")


def embedding_matrix(rows, width: int):
    """Validate each blob before joining so a short row cannot borrow the next row's bytes."""
    import numpy as np

    buffers = [row[-1] for row in rows]
    if width <= 0 or any(not isinstance(v, bytes) or len(v) != width * 4 for v in buffers):
        raise ValueError("invalid embedding dimensions")
    matrix = np.frombuffer(b"".join(buffers), dtype="<f4").reshape(len(rows), width)
    if not np.isfinite(matrix).all():
        raise ValueError("non-finite embedding")
    return matrix


def rank_embeddings(
    cursor: sqlite3.Cursor, query: Any, cap: int, *, minimum: float | None = None
) -> dict[int, float]:
    """Retain IDs and scores, validating the full candidate set in bounded batches."""
    import numpy as np

    ids = []
    blocks = []
    while rows := cursor.fetchmany(1024):
        matrix = embedding_matrix(rows, len(query))
        scores = np.einsum("ij,j->i", matrix, query)
        if not np.isfinite(scores).all():
            raise ValueError("non-finite embedding similarity")
        ids.extend(row[0] for row in rows)
        blocks.append(scores)
    if not ids:
        return {}
    values = np.concatenate(blocks)
    top = np.argsort(-values, kind="stable")[:cap]
    return {ids[i]: float(values[i]) for i in top if minimum is None or values[i] >= minimum}


def embed(db: sqlite3.Connection, text: str) -> Any:
    """Project into a locally fitted latent semantic space, with no network or model loading."""
    import numpy as np

    counts = Counter(re.findall(TOKEN, terms(text).lower()))
    if not counts:
        return None
    weights = []
    keys = list(counts)
    for start in range(0, len(keys), 400):
        batch = keys[start : start + 400]
        sql = (
            "SELECT token,weights FROM model WHERE token IN (" + ",".join("?" for _ in batch) + ")"
        )
        for token, vector in db.execute(sql, batch):
            weights.append(np.frombuffer(vector, dtype="<f4") * (1 + np.log(counts[token])))
    if not weights:
        return None
    value = np.sum(weights, axis=0)
    if not value.size or not np.isfinite(value).all():
        raise ValueError("invalid query embedding")
    return (value / max(1e-10, float(np.linalg.norm(value)))).astype("<f4")


def first_passage(db: sqlite3.Connection, rid: int, part: int = 0) -> sqlite3.Row:
    row = db.execute(
        """SELECT locator,body FROM spans s JOIN passages p ON p.rowid=s.seq
                      WHERE s.rid=? AND s.part=?""",
        (rid, part),
    ).fetchone()
    if row is None:
        raise ValueError("passage out of range")
    return row


def project(db: sqlite3.Connection, rid: int) -> None:
    if not db.execute("SELECT 1 FROM model LIMIT 1").fetchone():
        return
    title, tags = db.execute("SELECT title,tags FROM records WHERE rid=?", (rid,)).fetchone()
    vector = embed(db, description(title, tags, first_passage(db, rid)[1]))
    if vector is not None:
        db.execute("INSERT INTO vectors VALUES(?,?)", (rid, vector.tobytes()))


def snapshot(db: sqlite3.Connection) -> int:
    return int(db.execute("SELECT coalesce(max(seq),0) FROM history").fetchone()[0])


def fingerprint(db: sqlite3.Connection) -> str:
    rows = db.execute("SELECT id,fp FROM records WHERE revision=0 ORDER BY id")
    return digest("".join(uid + fp for uid, fp in rows))
