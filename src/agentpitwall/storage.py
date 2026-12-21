"""DuckDB storage layer for resumable benchmark runs, exports, and analytics."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from agentpitwall.suite.checks import CheckResult
from agentpitwall.suite.schema import AgentRun, TaskSpec


class ResultsStore:
    """Single-file DuckDB store for runs, trial outcomes, and check assertions."""

    def __init__(self, path: str | Path = "results.duckdb") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.path))
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                suite_name TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                repeats INTEGER NOT NULL,
                models_json TEXT NOT NULL,
                simulated INTEGER NOT NULL,
                config_json TEXT
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trials (
                run_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                template_id TEXT NOT NULL,
                category TEXT NOT NULL,
                difficulty TEXT NOT NULL,
                model TEXT NOT NULL,
                repeat_idx INTEGER NOT NULL,
                seed INTEGER NOT NULL,
                passed BOOLEAN NOT NULL,
                steps INTEGER NOT NULL,
                valid_json_rate DOUBLE NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                latency_ms DOUBLE NOT NULL,
                shadow_cost DOUBLE NOT NULL,
                retries INTEGER NOT NULL,
                cache_hits INTEGER NOT NULL,
                fallback_used BOOLEAN NOT NULL,
                simulated BOOLEAN NOT NULL,
                error TEXT,
                prompt_len INTEGER NOT NULL,
                num_tools INTEGER NOT NULL,
                estimated_steps INTEGER NOT NULL,
                prompt_text TEXT NOT NULL,
                final_answer TEXT NOT NULL,
                tool_calls_json TEXT NOT NULL,
                approvals_json TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                PRIMARY KEY (run_id, task_id, model, repeat_idx)
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS checks (
                run_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                model TEXT NOT NULL,
                repeat_idx INTEGER NOT NULL,
                check_name TEXT NOT NULL,
                passed BOOLEAN NOT NULL,
                detail TEXT NOT NULL
            )
            """
        )

    def create_or_update_run(
        self,
        *,
        run_id: str,
        suite_name: str,
        repeats: int,
        models: list[str],
        simulated: bool,
        config: dict[str, Any] | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        existing = self.conn.execute(
            "SELECT started_at FROM runs WHERE run_id = ?", [run_id]
        ).fetchone()
        started_at = existing[0] if existing else now
        self.conn.execute(
            """
            INSERT OR REPLACE INTO runs
            (run_id, suite_name, started_at, finished_at, repeats, models_json, simulated, config_json)
            VALUES (?, ?, ?, NULL, ?, ?, ?, ?)
            """,
            [
                run_id,
                suite_name,
                started_at,
                repeats,
                json.dumps(models),
                1 if simulated else 0,
                json.dumps(config or {}),
            ],
        )

    def mark_run_finished(self, run_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            "UPDATE runs SET finished_at = ? WHERE run_id = ?", [now, run_id]
        )

    def completed_keys(self, run_id: str) -> set[tuple[str, str, int]]:
        rows = self.conn.execute(
            "SELECT task_id, model, repeat_idx FROM trials WHERE run_id = ?",
            [run_id],
        ).fetchall()
        return {(str(r[0]), str(r[1]), int(r[2])) for r in rows}

    def record_trial(
        self,
        *,
        run_id: str,
        task: TaskSpec,
        model: str,
        repeat_idx: int,
        seed: int,
        passed: bool,
        agent_run: AgentRun,
        checks: list[CheckResult],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        est_steps = task.estimated_steps or max(2, len(task.tools))
        self.conn.execute(
            """
            INSERT OR REPLACE INTO trials (
                run_id, task_id, template_id, category, difficulty, model, repeat_idx, seed,
                passed, steps, valid_json_rate, prompt_tokens, completion_tokens, total_tokens,
                latency_ms, shadow_cost, retries, cache_hits, fallback_used, simulated, error,
                prompt_len, num_tools, estimated_steps, prompt_text, final_answer,
                tool_calls_json, approvals_json, recorded_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?
            )
            """,
            [
                run_id,
                task.id,
                task.resolved_template_id,
                task.category,
                task.difficulty,
                model,
                repeat_idx,
                seed,
                bool(passed),
                int(agent_run.steps),
                float(agent_run.valid_action_json_rate),
                int(agent_run.prompt_tokens),
                int(agent_run.completion_tokens),
                int(agent_run.total_tokens),
                float(agent_run.latency_ms),
                float(agent_run.shadow_cost),
                int(agent_run.retries),
                int(agent_run.cache_hits),
                bool(agent_run.fallback_used),
                bool(agent_run.simulated),
                agent_run.error,
                len(task.prompt),
                len(task.tools),
                est_steps,
                task.prompt,
                agent_run.final_answer,
                json.dumps([tc.model_dump() for tc in agent_run.tool_calls]),
                json.dumps([ap.model_dump() for ap in agent_run.approvals]),
                now,
            ],
        )
        self.conn.execute(
            """
            DELETE FROM checks
            WHERE run_id = ? AND task_id = ? AND model = ? AND repeat_idx = ?
            """,
            [run_id, task.id, model, repeat_idx],
        )
        if checks:
            self.conn.executemany(
                """
                INSERT INTO checks (run_id, task_id, model, repeat_idx, check_name, passed, detail)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    [run_id, task.id, model, repeat_idx, c.name, bool(c.passed), c.detail]
                    for c in checks
                ],
            )

    def fetch_trials(self, run_id: str | None = None) -> list[dict[str, Any]]:
        if run_id:
            rel = self.conn.execute(
                "SELECT * FROM trials WHERE run_id = ? ORDER BY model, task_id, repeat_idx",
                [run_id],
            )
        else:
            rel = self.conn.execute(
                "SELECT * FROM trials ORDER BY recorded_at, model, task_id, repeat_idx"
            )
        cols = [desc[0] for desc in rel.description or []]
        return [dict(zip(cols, row, strict=True)) for row in rel.fetchall()]

    def fetch_latest_run_id(self) -> str | None:
        row = self.conn.execute(
            "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        return str(row[0]) if row else None

    def fetch_run_meta(self, run_id: str) -> dict[str, Any] | None:
        rel = self.conn.execute("SELECT * FROM runs WHERE run_id = ?", [run_id])
        row = rel.fetchone()
        if not row:
            return None
        cols = [desc[0] for desc in rel.description or []]
        data = dict(zip(cols, row, strict=True))
        data["simulated"] = bool(data["simulated"])
        data["models"] = json.loads(data.pop("models_json"))
        data["config"] = json.loads(data.pop("config_json") or "{}")
        return data

    def export_csv(self, output_path: str | Path, run_id: str | None = None) -> Path:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        escaped = str(dest).replace("'", "''")
        if run_id:
            rid = run_id.replace("'", "''")
            self.conn.execute(
                f"COPY (SELECT * FROM trials WHERE run_id = '{rid}') TO '{escaped}' (HEADER, DELIMITER ',')"
            )
        else:
            self.conn.execute(
                f"COPY trials TO '{escaped}' (HEADER, DELIMITER ',')"
            )
        return dest

    def export_parquet(self, output_path: str | Path, run_id: str | None = None) -> Path:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        escaped = str(dest).replace("'", "''")
        if run_id:
            rid = run_id.replace("'", "''")
            self.conn.execute(
                f"COPY (SELECT * FROM trials WHERE run_id = '{rid}') TO '{escaped}' (FORMAT PARQUET)"
            )
        else:
            self.conn.execute(
                f"COPY trials TO '{escaped}' (FORMAT PARQUET)"
            )
        return dest

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> ResultsStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
