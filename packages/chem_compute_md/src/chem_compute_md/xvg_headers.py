"""Keep Grace annotations independent of the raw numeric observations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_HEADER = re.compile(r"^@\s*(title|[xy]axis\s+label|s(\d+)\s+legend)\b(.*)$", re.IGNORECASE)
_TIME = re.compile(
    r"^(?:lag(?:\s+time)?|time(?:\s+(?:lag|interval))?|tau|τ|t|Δt|时间(?:间隔)?)\b",
    re.IGNORECASE,
)
_MSD = re.compile(r"(?:\bmsd\b|mean[\s-]+squared?[\s-]+displacements?\b|均方位移)", re.I)
_OTHER = re.compile(
    r"(?<![a-z0-9])(?:rmsd|rmsf|msf|vacf|rdf|velocity|temperature|pressure|energy|density|gyration"
    r"|stderr|stddev|sem|standard[\s-]+deviation|error|uncertainty|residuals?)(?![a-z0-9])"
    r"|root[\s-]+mean[\s-]+square|均方根",
    re.I,
)
_UNITS = {
    "fs": "fs",
    "ps": "ps",
    "ns": "ns",
    "s": "s",
    "femtosecond": "fs",
    "picosecond": "ps",
    "nanosecond": "ns",
    "second": "s",
    "nm^2": "nm^2",
    "m^2": "m^2",
    "A^2": "angstrom^2",
    "Å^2": "angstrom^2",
    "angstrom^2": "angstrom^2",
    "Angstrom^2": "angstrom^2",
    "ångström^2": "angstrom^2",
    "Ångström^2": "angstrom^2",
}
_DIMENSION = re.compile(r"(?<!\w)([123])\s*[- ]?d\b|\b(lateral|xyz|xy|xz|yz|x|y|z)\b", re.I)
_SUFFIX = re.compile(r"\(([^()]*)\)|\[([^\[\]]*)\]|/\s*([^\s]+)")
_TIME_SUFFIX = re.compile(r"(?:^|\s)(?:time|lag|tau|τ|Δt)\s*$", re.I)


def _plain(text: str) -> str:
    # Grace superscripts and Symbol-font Greek tau. Preserve SI case.
    text = re.sub(r"\\S\s*2\s*\\N", "^2", text)
    text = re.sub(r"\\xt(?:\\f\{\}|\\x)", "τ", text)
    text = re.sub(r"\\xD(?:\\f\{\}|\\x)t", "Δt", text)
    text = re.sub(r"(?i)\bMSD[_-](?=(?:[xyz]{1,3}|[123]D|lateral)\b)", "MSD ", text)
    text = re.sub(r"\\s([xyz]{1,3})\\N", r" \1", text)
    text = text.replace("²", "^2").replace("Å", "Å")
    text = re.sub(r"\^(?:\{2\}|\(2\))|\*\*2", "^2", text)
    text = re.sub(r"(?<!\w)(nm|m|A|Å|[Aa]ngstrom)2\b", r"\1^2", text)
    return " ".join(text.split())


def _unit(token: str) -> str | None:
    token = token.strip()
    if token.endswith("seconds"):
        token = token[:-1]
    return _UNITS.get(token)


def _annotation_tokens(text: str) -> list[tuple[str, str]]:
    """A group name may accompany units, even without an observable name."""
    tokens = []
    for match in _SUFFIX.finditer(text):
        token = next(v for v in match.groups() if v is not None).strip()
        if token in {"A", "s", "m"} and not _MSD.search(text):
            continue  # A chain name by itself is not a declaration of units.
        if _unit(token) or re.search(r"\^|^(nm|pm|Å|A|m)$", token):
            axis = "time" if _TIME_SUFFIX.search(text[: match.start()]) else "msd"
            tokens.append((axis, token))
    return tokens


def _axis_token(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    suffix = _SUFFIX.fullmatch(text)
    if suffix:
        return next(v for v in suffix.groups() if v is not None).strip() or text
    return text.removeprefix(":").strip() or text


def _component_free(text: str) -> str:
    return re.sub(r"\(\s*\)|\[\s*\]", "", _DIMENSION.sub("", text))


def _axis_identity(text: str) -> str:
    """Equate unit notation, but never merge different series names or axes."""

    def canonical(match: re.Match[str]) -> str:
        unit = _unit(next(v for v in match.groups() if v is not None))
        return f"({unit})" if unit else match[0]

    return _SUFFIX.sub(canonical, _plain(text))


def msd_series_identity(evidence: dict[str, Any]) -> tuple[str, ...]:
    """Compare observable and projection labels independently of converted units."""
    labels = evidence["labels"]
    index = evidence["series_index"]
    legend = _plain(labels.get(f"s{index}", ""))
    native = re.match(r"^(D\[.*?\])\s*=", legend)
    group = native[1] if native else legend or f"s{index}"
    # Keep the component in the axis declaration. Removing the entire label
    # would equate e.g. MSD (xy) with MSD (xz) at the same dimensionality.
    axis = _plain(labels.get("yaxis", ""))
    return (_plain(labels.get("title", "")), _unit_free_axis(axis), group)


def _unit_free_axis(text: str) -> str:
    return _SUFFIX.sub(
        lambda m: "" if _unit(next(v for v in m.groups() if v is not None)) else m[0], text
    ).strip()


def describes_msd(text: str) -> bool:
    return bool(_MSD.search(_plain(text)))


@dataclass
class XvgHeaders:
    """Keep the first declaration and one conflicting example per field."""

    values: dict[str, str] = field(default_factory=dict)
    conflicts: dict[str, list[str]] = field(default_factory=dict)

    def observe(self, line: str) -> None:
        match = _HEADER.match(line)
        if match is None:
            return
        if match[2] is not None:
            index = int(match[2])
            if index >= 32:
                raise ValueError("xvg_plot_series_limit_exceeded")
            key = f"s{index}"
        else:
            key = match[1].split()[0].lower()
        quoted = re.fullmatch(r'\s*"([^"]*)"\s*(?:#.*)?', match[3])
        if not quoted or len(quoted[1]) > 1024:
            self.conflicts.setdefault(key, [line[:160]])
            return
        value = quoted[1].strip()
        first = self.values.setdefault(key, value)
        if first != value and (
            key not in ("xaxis", "yaxis") or _axis_identity(first) != _axis_identity(value)
        ):
            self.conflicts.setdefault(key, [first, value])

    def plot_label(self, key: str, fallback: str) -> str:
        if key in self.conflicts:
            return f"{key} (元数据冲突)"
        return self.values.get(key) or fallback


def _quantity_dimension(text: str) -> set[int]:
    return {
        int(m[1]) if m[1] else 2 if m[2].lower() == "lateral" else len(m[2])
        for m in _DIMENSION.finditer(text)
    }


def msd_evidence(
    headers: XvgHeaders, index: int, time_unit: str, msd_unit: str, dimensions: int
) -> tuple[dict[str, Any], str | None]:
    """Check declarations against the selected series, never infer units from scale."""
    keys = ("xaxis", "yaxis", "title", f"s{index}")
    evidence: dict[str, Any] = {
        "series_index": index,
        "labels": {k: headers.values[k] for k in keys if k in headers.values},
        "unit_source": {"time": "caller", "msd": "caller"},
    }
    conflicts = {k: headers.conflicts[k] for k in keys if k in headers.conflicts}
    if conflicts:
        evidence["conflicts"] = conflicts
        return evidence, "xvg_metadata_conflict"
    for key in keys:
        label = _plain(headers.values.get(key, ""))
        if not label:
            continue
        horizontal = key == "xaxis"
        # D[group] is the native fit, not a unit on the displacement samples.
        if key.startswith("s") and re.match(r"^D\[.*?\]\s*=", label):
            continue
        if _OTHER.search(label):
            return evidence, "xvg_msd_observable_conflict"
        observable = _MSD.search(label)
        if not horizontal and (observable or _DIMENSION.fullmatch(label)):
            dims = _quantity_dimension(label)
            if dims and dims != {dimensions}:
                return evidence, "xvg_msd_dimension_conflict"
        if horizontal:
            if observable or re.search(r"\b(step|frame|index|absolute|simulation)\b", label, re.I):
                return evidence, "xvg_msd_time_axis_conflict"
            tokens = [("time", _axis_token(_TIME.sub("", label, count=1)))]
        elif key == "yaxis":
            token = _axis_token(
                _component_free(_MSD.sub("", label, count=1)) if observable else label
            )
            if not observable and not _unit(token):
                return evidence, "xvg_msd_observable_conflict"
            tokens = [("msd", token)]
        else:
            tokens = _annotation_tokens(label)
        for axis, token in tokens:
            if not token:
                continue
            if _unit(token) != (time_unit if axis == "time" else msd_unit):
                return evidence, "xvg_msd_unit_conflict"
            evidence["unit_source"][axis] = "header_and_caller"
    return evidence, None
