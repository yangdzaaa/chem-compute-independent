"""Read one explicit project mechanism through the usual protected file store."""

import os


def read_mechanism(path: str) -> bytes:
    from chem_compute_ops.project_application import ProjectApplication
    from chem_compute_ops.project_file_store import ProjectFileStore

    root = os.environ.get("CHEM_COMPUTE_PROJECT_ROOT")
    if not root:
        raise ValueError("cantera_mechanism_requires_project_root")
    app = ProjectApplication(root)
    files = ProjectFileStore(
        app.project_root, app.authority_context["evidence_root"],
        durable_store=app.durable_store, protection_snapshot=app.protection_snapshot,
    )
    with files.open_binary(path) as stream:
        info = os.fstat(stream.fileno())
        if info.st_nlink != 1:
            raise ValueError("cantera_project_mechanism_requires_single_link")
        if info.st_size > files.max_file_bytes:
            raise ValueError("file_size_limit_exceeded")
        data = stream.read(info.st_size + 1)
        if len(data) != info.st_size:
            raise ValueError("external_file_changed_during_read")
    return data
