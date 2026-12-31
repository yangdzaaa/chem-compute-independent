"""Compatibility entry for the command linked by the sibling skills."""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    directory = Path(__file__).resolve().parent / "assets" / "chemexpert-73"
    sys.path.insert(0, str(directory))
    runpy.run_path(str(directory / "guide.py"), run_name="__main__")
