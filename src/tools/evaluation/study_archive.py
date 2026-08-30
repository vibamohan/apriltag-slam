#!/usr/bin/env python3
"""Freeze or verify an immutable publication-study file manifest."""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import os


EXCLUDED = {"archive_manifest.json", ".study.lock", "study_state.json"}


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def inventory(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            target = os.readlink(path)
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                raise ValueError(f"archive symlink escapes study root: {path} -> {target}")
            files[str(path.relative_to(root))] = {"type": "symlink", "target": target}
        elif path.is_file() and path.name not in EXCLUDED:
            files[str(path.relative_to(root))] = {
                "type": "file", "sha256": digest(path), "bytes": path.stat().st_size}
    return files


def validate_trials(root):
    trial_files = sorted(root.glob("**/trial.json"))
    if not trial_files:
        raise ValueError("study contains no trial metadata")
    for trial_path in trial_files:
        value = json.loads(trial_path.read_text())
        if value.get("status") != "validated":
            continue
        hashes = value.get("bag_files_sha256")
        if not hashes:
            raise ValueError(f"validated trial lacks bag hashes: {trial_path}")
        for relative, expected in hashes.items():
            path = trial_path.parent / relative
            if not path.is_file() or digest(path) != expected:
                raise ValueError(f"bag hash mismatch: {path}")
    return {"trial_count": len(trial_files),
            "validated_trial_count": sum(
                json.loads(path.read_text()).get("status") == "validated"
                for path in trial_files)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study_root", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root = args.study_root.resolve()
    manifest_path = root / "archive_manifest.json"
    trial_summary = validate_trials(root)
    current = inventory(root)
    if args.verify:
        frozen = json.loads(manifest_path.read_text())
        if frozen.get("schema_version") != 2:
            raise ValueError("unsupported archive manifest schema")
        if frozen.get("trial_summary") != trial_summary:
            raise ValueError("archive trial summary differs from current validated trials")
        if frozen.get("files") != current:
            missing = sorted(set(frozen.get("files", {})) - set(current))
            added = sorted(set(current) - set(frozen.get("files", {})))
            changed = sorted(path for path in set(current) & set(frozen.get("files", {}))
                             if current[path] != frozen["files"][path])
            raise ValueError(
                f"archive mismatch; missing={missing}, added={added}, changed={changed}")
        print(manifest_path)
        return
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite frozen archive: {manifest_path}")
    manifest = {"schema_version": 2,
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "trial_summary": trial_summary,
                "files": current}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(manifest_path)


if __name__ == "__main__":
    main()
