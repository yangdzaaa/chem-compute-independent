"""Select named JSON paths, retaining array positions and explicit missing evidence."""

from __future__ import annotations


def select_result_fields(result: dict, fields: list[str], keep: set[str]) -> tuple[dict, dict]:
    """Preserve mandatory status and identity fields even inside arrays."""
    missing = []
    missing_count = 0
    tree = {}
    for path in fields:
        branch = tree
        for part in path.split("."):
            branch = branch.setdefault(part, {})
        branch[None] = True

    def unavailable(branch, prefix):
        nonlocal missing_count
        if None in branch:
            missing_count += 1
            if len(missing) < 32:
                missing.append(prefix)
            return
        for name, nested in branch.items():
            unavailable(nested, f"{prefix}.{name}")

    def project(value, branch, prefix):
        if None in branch:
            return value
        if isinstance(value, (list, tuple)):
            return [project(item, branch, f"{prefix}[{idx}]") for idx, item in enumerate(value)]
        if not isinstance(value, dict):
            unavailable(branch, prefix)
            return None
        row = {k: v for k, v in value.items() if k in keep}
        for name, nested in branch.items():
            path = f"{prefix}.{name}" if prefix else name
            if name not in value:
                unavailable(nested, path)
            elif name not in keep:
                row[name] = project(value[name], nested, path)
        return row

    selected = project(result, tree, "")
    selection = {"fields": fields, "missing": missing}
    if missing_count > len(missing):
        selection["missing_count"] = missing_count
    return selected, selection
