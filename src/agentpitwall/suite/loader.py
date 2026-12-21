"""YAML loader and validator for AgentPitwall evaluation suites."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from agentpitwall.suite.schema import TaskSpec


def load_suite(path: str | Path) -> list[TaskSpec]:
    """Load and validate tasks from a single YAML file or directory of YAML files."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Suite path not found: {target}")
    if target.is_dir():
        return load_suite_dir(target)
    return _load_yaml_file(target)


def load_suite_dir(directory: str | Path) -> list[TaskSpec]:
    """Load all `.yaml`/`.yml` task files under a directory sorted by filename."""
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"Expected suite directory: {root}")
    files = sorted(list(root.glob("*.yaml")) + list(root.glob("*.yml")))
    if not files:
        raise ValueError(f"No YAML suite files found in {root}")

    tasks: list[TaskSpec] = []
    seen_ids: set[str] = set()
    for file_path in files:
        for task in _load_yaml_file(file_path):
            if task.id in seen_ids:
                raise ValueError(f"Duplicate task id '{task.id}' found in {file_path}")
            seen_ids.add(task.id)
            tasks.append(task)
    return tasks


def _load_yaml_file(file_path: Path) -> list[TaskSpec]:
    raw: Any = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    if raw is None:
        return []
    if isinstance(raw, dict) and "tasks" in raw:
        items = raw["tasks"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(
            f"Suite file {file_path} must be a YAML list of tasks or a mapping with 'tasks'."
        )
    if not isinstance(items, list):
        raise ValueError(f"Expected task list in {file_path}.")

    tasks: list[TaskSpec] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Task #{idx} in {file_path} must be a mapping.")
        tasks.append(TaskSpec.model_validate(item))
    return tasks


def write_suite_yaml(tasks: list[TaskSpec], path: str | Path) -> Path:
    """Serialize a list of TaskSpec objects to clean YAML."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = [task.model_dump(exclude_none=True, exclude_defaults=True) for task in tasks]
    # Keep mandatory keys visible for human readability
    for task, entry in zip(tasks, payload, strict=True):
        entry.setdefault("id", task.id)
        entry.setdefault("category", task.category)
        entry.setdefault("difficulty", task.difficulty)
        entry.setdefault("prompt", task.prompt)
        entry.setdefault("tools", task.tools)
        entry.setdefault("expect", task.expect.model_dump(exclude_none=True))
    dest.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return dest
