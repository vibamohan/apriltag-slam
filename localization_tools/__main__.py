#!/usr/bin/env python3
"""CLI entrypoint for consolidated localization tools."""

import sys
from pathlib import Path

# Add the current directory to Python path
sys.path.insert(0, str(Path(__file__).parent))

from consolidated import main

if __name__ == "__main__":
    main()