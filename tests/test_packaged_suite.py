"""The starter suite must be found regardless of the current working directory."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentpitwall.cli import _resolve_suite_path


def test_starter_suite_resolves_from_any_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = _resolve_suite_path("starter")
    assert path.is_dir()
    assert any(path.glob("*.yaml"))


def test_custom_suite_path_is_passed_through() -> None:
    assert _resolve_suite_path("my/own/suite") == Path("my/own/suite")
