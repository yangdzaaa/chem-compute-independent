"""Catalog readers do not need to instantiate or import engine implementations."""

import subprocess
import sys
from pathlib import Path


def test_campaign_schema_import_defers_engine_inventory(tmp_path: Path) -> None:
    # Use a fresh interpreter: test collection may already have loaded plugins.
    packages = Path(__file__).resolve().parents[2]
    sources = sorted(str(path) for path in packages.glob("*/src"))
    code = """
import sys
sys.path[:0] = sys.argv[1:]
from chem_compute_campaign.free_energy_profile import CHEProfile, SiteComparison
from chem_compute_campaign import build_builtin_plugin_registry

assert CHEProfile.model_json_schema() and SiteComparison.model_json_schema()
plugins = {f"chem_compute_{engine}.plugin" for engine in ("gaussian", "md", "ml", "orca")}
assert not plugins.intersection(sys.modules), plugins.intersection(sys.modules)
registry = build_builtin_plugin_registry()
assert registry.list_ids() == ["gaussian.default", "md.default", "ml.default", "orca.default", "vasp.default"]
assert plugins.issubset(sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code, *sources], cwd=tmp_path, check=True)
