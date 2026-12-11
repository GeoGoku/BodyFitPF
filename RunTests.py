"""RUNTESTS runs the optional numerical checks.

Author: Tao Chen
Email: chentaosx@hotmail.com
"""
from pathlib import Path
import unittest

if __name__ == "__main__":
    rootDir = Path(__file__).resolve().parent
    suite = unittest.defaultTestLoader.discover(str(rootDir / "tests"),
                                                pattern="Test*.py", top_level_dir=str(rootDir))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
