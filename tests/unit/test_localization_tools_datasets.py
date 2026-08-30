from localization_tools import datasets


def test_generate_study_manifest_has_expected_worlds():
    payload = datasets.generate("diagnosis", 2, 1)
    assert payload["schema_version"] == 2
    assert payload["name"] == "diagnosis_study_v2"
    assert len(payload["trials"]) > 0
    assert "static_world" in datasets.WORLDS


def test_generate_minority_campaign_has_expected_name():
    payload = datasets.generate_minority()
    assert payload["name"] == "minority_development_campaign_v1"
    assert payload["duration_seconds"] == 18.0

