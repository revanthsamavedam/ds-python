#!/usr/bin/env python3
"""Run every part demo, then the full test suite.

Usage: python3 run_all.py
"""
import subprocess
import sys

DEMOS = [f"dsys.part{i}_demo" for i in range(1, 7)]


def main():
    for demo in DEMOS:
        print(f"=== {demo} ===")
        r = subprocess.run([sys.executable, "-m", demo])
        if r.returncode != 0:
            raise SystemExit(f"demo failed: {demo}")
    print("=== pytest tests/ -q ===")
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q"])
    if r.returncode != 0:
        raise SystemExit("tests failed")
    print("ALL GREEN: 6 demos + full test suite passed.")


if __name__ == "__main__":
    main()
