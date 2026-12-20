from pathlib import Path

import pytest

from agent_runtime.models import MockModel
from examples.developer_assistant import main


def test_registered_tools_read_project_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nrequires-python = ">=3.12,<3.14"\n', encoding="utf-8"
    )
    (tmp_path / "README.md").write_text(
        "# Demo\n\n## Development checks\n\npytest -q\n\n## License\n\nMIT\n",
        encoding="utf-8",
    )

    model = MockModel("OK")
    agent = main.build_agent(model)

    assert agent.execute_tool("read_python_requirement", {}) == ">=3.12,<3.14"
    assert agent.execute_tool("read_development_checks", {}) == "pytest -q"
    assert model.requests == []
