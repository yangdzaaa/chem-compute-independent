"""Bind the ML runbook to a test-owned project and evidence scope."""

from pathlib import Path

from packages.chem_compute_core.tests._mcp_test_helpers import skill_example


def method_arguments(
    case: str, project: Path, artifacts: Path, output: Path | None = None, *,
    skills_root: Path | None = None,
) -> dict:
    tool = "mlp_read_receipt" if output is None else "ml_train_mlp"
    example = skill_example(
        "chem-ml-real-compute-runbook", tool, case=case, reference="methods.md", skills_root=skills_root,
    )
    if "arguments" in example:
        assert example["server"] == "ml-train" and example["tool"] == tool
        example = example["arguments"]
    paths = {
        "project_root": ("<local project>", project),
        "artifact_read_root": ("<existing evidence root>", artifacts),
    }
    if output is not None:
        paths["output_dir"] = ("<existing evidence directory>", output)
    assert set(example) == {*paths, "request"}
    for key, (placeholder, path) in paths.items():
        assert example[key] == placeholder and path.is_absolute() and path.is_dir()
        example[key] = str(path)
    return example
