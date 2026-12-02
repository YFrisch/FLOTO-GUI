from click.testing import CliRunner

from floto_gui.explainability import cli as cli_module


def test_help_does_not_construct_runtime(monkeypatch):
    def fail_if_called(_config_path):
        raise AssertionError("runtime should be lazy")

    monkeypatch.setattr(cli_module, "prepare_environment", fail_if_called)

    result = CliRunner().invoke(cli_module.cli, ["--help"])

    assert result.exit_code == 0
    assert "FLOTO evaluation and explainability" in result.output
