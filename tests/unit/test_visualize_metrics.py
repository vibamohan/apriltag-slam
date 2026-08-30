import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "visualize_metrics", ROOT / "src/tools/evaluation/visualize_metrics.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_confusion_data_preserves_missing_classes_and_counts():
    labels, matrix = MODULE.confusion_data({
        "confusion_matrix": {"healthy->healthy": 3, "moved->healthy": 2}
    })
    assert labels == ["healthy", "moved"]
    assert matrix[labels.index("moved")][labels.index("healthy")] == 2


def test_first_value_does_not_turn_missing_into_zero():
    loaded = [("first", {"moved_recall": None}), ("second", {"moved_recall": 0.0})]
    assert MODULE.first_value(loaded, "moved_recall") == ("second", 0.0)
