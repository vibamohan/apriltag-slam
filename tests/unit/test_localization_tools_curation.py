from localization_tools import datasets


def test_curate_empty_root_returns_empty_manifest(tmp_path):
    payload = datasets.curate(tmp_path)
    assert payload["schema_version"] == 1
    assert payload["accepted_count"] == 0
    assert payload["rejected_count"] == 0

