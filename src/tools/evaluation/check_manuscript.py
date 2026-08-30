#!/usr/bin/env python3
"""Check generic mechanical IEEE conference PDF constraints."""

import argparse
from pathlib import Path
import re
import subprocess


FORBIDDEN = ("TO BE COMPLETED BEFORE SUBMISSION", "AUTHOR NAMES AND AFFILIATIONS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--max-pages", type=int, default=8,
                        help="override with the selected conference's limit")
    args = parser.parse_args()
    source = args.pdf.with_name("main.tex")
    if source.exists():
        placeholders = [value for value in FORBIDDEN if value in source.read_text()]
        if placeholders:
            raise ValueError(f"submission placeholders remain: {placeholders}")
    result = subprocess.run(["pdfinfo", str(args.pdf)], check=True, text=True,
                            capture_output=True).stdout
    pages = int(re.search(r"^Pages:\s+(\d+)$", result, re.MULTILINE).group(1))
    version = float(re.search(r"^PDF version:\s+([0-9.]+)$", result, re.MULTILINE).group(1))
    if pages > args.max_pages:
        raise ValueError(f"manuscript exceeds {args.max_pages} pages: {pages}")
    if version < 1.4:
        raise ValueError(f"PDF version must be at least 1.4: {version}")
    if args.pdf.stat().st_size > 5 * 1024 * 1024:
        raise ValueError("manuscript PDF exceeds 5 MiB")
    print(f"pages={pages} pdf_version={version} bytes={args.pdf.stat().st_size}")


if __name__ == "__main__":
    main()
