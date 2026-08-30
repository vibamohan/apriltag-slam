#!/usr/bin/env python3
"""Capture deterministic software and host provenance without installing anything."""

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def command(*args):
    result = subprocess.run(args, text=True, capture_output=True)
    return {"command": list(args), "returncode": result.returncode,
            "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = {
        "schema_version": 1, "captured_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "ros_distro": os.environ.get("ROS_DISTRO"),
        "git_revision": command("git", "rev-parse", "HEAD"),
        "git_status": command("git", "status", "--porcelain"),
        "pip_freeze": command(sys.executable, "-m", "pip", "freeze", "--all"),
        "dpkg_ros": command("dpkg-query", "-W", "ros-*"),
    }
    encoded = json.dumps(records, sort_keys=True).encode()
    records["content_sha256"] = hashlib.sha256(encoded).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
