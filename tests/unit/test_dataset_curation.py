import importlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


curator = importlib.import_module("localization_tools.datasets")


def make_run(root, name, coverage=1.0, applied=True):
    run = root / name
    features = run / "features"
    bag = run / "bag"
    features.mkdir(parents=True)
    bag.mkdir()
    (bag / "data.mcap").write_bytes(b"bag")
    decision = {"truth": "moved" if applied else "healthy"}
    (features / "decision_windows.jsonl").write_text(json.dumps(decision) + "\n")
    (features / "observations.jsonl").write_text("{}\n")
    (features / "repairs.jsonl").write_text("")
    (run / "evaluation.json").write_text(json.dumps({"event_coverage_rate": coverage}))
    trial = {"status": "validated", "git_dirty": False, "git_revision": "abc",
             "configuration_sha256": "0" * 64,
             "bag_files_sha256": {"bag/data.mcap": curator.digest(bag / "data.mcap")},
             "trial": {"id": name, "world": "static_world", "condition": name,
                       "seed": 1, "expected": {"diagnosis": "moved"}}}
    (run / "trial.json").write_text(json.dumps(trial))


def test_curator_accepts_only_complete_covered_minority_runs(tmp_path):
    make_run(tmp_path, "valid")
    make_run(tmp_path, "failed", coverage=0.0, applied=False)
    result = curator.curate(tmp_path, required_revision="abc")
    assert result["accepted_count"] == 1
    assert result["accepted"][0]["trial_id"] == "valid"
    assert result["rejected_count"] == 1
    assert "event_coverage_below_one" in result["rejected"][0]["reasons"]
    assert "missing_required_minority_windows" in result["rejected"][0]["reasons"]
