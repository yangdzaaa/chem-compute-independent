from __future__ import annotations

from chem_compute_core.plugin import PluginRegistry


def build_builtin_plugin_registry() -> PluginRegistry:
    """Build the cross-engine built-in registry without invoking a runner."""
    # Campaign schema discovery imports this module, not the engine registry.
    # Resolve the original plugin classes only when a caller requests it.
    from chem_compute_gaussian.plugin import GaussianEngine
    from chem_compute_md.plugin import MdEngine
    from chem_compute_ml.plugin import MlEngine
    from chem_compute_orca.plugin import OrcaEngine

    from chem_compute_vasp import create_vasp_engine

    registry = PluginRegistry()
    for engine in (create_vasp_engine(), GaussianEngine(), OrcaEngine(), MdEngine(), MlEngine()):
        registry.register(engine)
    return registry
