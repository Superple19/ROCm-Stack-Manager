"""Target-scoped subprocess environment construction."""

import os


def clean_environment(target):
    """Return a copy of os.environ isolated to the selected target environment."""

    environment = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "ROCM_PATH", "ROCM_HOME", "HIP_PATH"):
        environment.pop(name, None)
    local_paths = [
        target.root,
        target.python_executable.parent if target.python_executable else None,
        target.root / "bin",
        target.root / "Library" / "bin",
        target.root / "Scripts",
    ]
    local_path_text = os.pathsep.join(str(path) for path in local_paths if path)
    if local_path_text:
        environment["PATH"] = local_path_text + os.pathsep + environment.get("PATH", "")
    return environment
