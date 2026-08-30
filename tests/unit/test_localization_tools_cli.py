from localization_tools.cli import build_parser


def test_cli_exposes_expected_groups():
    parser = build_parser()
    help_text = parser.format_help()
    assert "datasets" in help_text
    assert "evaluation" in help_text
    assert "gnn" in help_text
    assert "experiments" in help_text

