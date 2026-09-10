"""
narrative-layer-agents :: shared library.

This package is imported, never executed as a pipeline step. Scripts add the
repository root to sys.path with a three-line preamble and then import from
here:

    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from src.config import load_config
    from src.logging_utils import start_run

Scripts nested one level deeper (analysis/rq1_*/run_rq1.py) use parents[2].
"""

__version__ = "0.1.0"
