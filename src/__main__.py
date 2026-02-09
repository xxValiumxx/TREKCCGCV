#!/usr/bin/env python3
"""CLI entry point: python -m src"""

import sys
from src.scanner import run_scanner

if __name__ == "__main__":
    camera = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    run_scanner(camera)
