from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_runtime_is_pinned_to_lyrical_resolute():
    dockerfile = (ROOT / "Dockerfile").read_text()
    setup = (ROOT / "SETUP.md").read_text()
    assert "FROM ros:lyrical-ros-base-resolute" in dockerfile
    assert "/opt/ros/lyrical/setup.bash" in setup
    assert "Ubuntu 26.04" in setup


def test_retired_jazzy_tooling_is_not_reintroduced():
    retired = ("pixi.toml", "pixi.lock", "build_homebrew_plugin.zsh")
    for name in retired:
        assert not any(ROOT.rglob(name)), f"retired migration artifact returned: {name}"
    tracked_text = [ROOT / "Dockerfile", ROOT / "SETUP.md", ROOT / ".devcontainer/devcontainer.json"]
    for path in tracked_text:
        text = path.read_text().lower()
        assert "jazzy" not in text and "noble" not in text


def test_vm_workflow_scripts_exist_and_are_executable():
    for name in ("setup_ubuntu.bash", "workspace.bash"):
        script = ROOT / "scripts" / name
        assert script.is_file()
        assert script.stat().st_mode & 0o111
