#!/usr/bin/env python3
"""Root-level pipeline verifier entrypoint delegating to src/verify_pipeline.py."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "src" / "verify_pipeline.py"), run_name="__main__")
