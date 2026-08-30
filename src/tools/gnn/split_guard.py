"""Dependency-free fitting guards for protected dataset splits."""

import json


def reject_test_payloads(dataset):
    manifest = json.loads((dataset / "manifest.json").read_text())
    forbidden = []
    for name in manifest["files"]:
        payload = json.loads((dataset / name).read_text())
        if payload.get("split") == "test":
            forbidden.append(name)
    if forbidden:
        raise ValueError(
            "training dataset contains protected test payloads; build a train/validation-only "
            f"dataset before fitting: {forbidden}")
