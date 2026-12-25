"""Register system prompts in the MLflow Prompt Registry."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

AGENTS_DIR = Path(__file__).resolve().parents[1] / "seeds" / "agents"
DEFAULT_ALIAS = "production"


def _agent_prompt(agent_id: str) -> str:
    """The ``system_prompt`` of ``seeds/agents/<agent_id>.yaml``."""
    from seeds.load_missions import load_agent_file

    path = AGENTS_DIR / f"{agent_id}.yaml"
    if not path.is_file():
        raise SystemExit(f"No agent YAML found: {path}")
    prompt = (load_agent_file(path).get("system_prompt") or "").strip()
    if not prompt:
        raise SystemExit(f"{path} has no system_prompt")
    return prompt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Register an agent's system prompt in MLflow, named after the agent id."
    )
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"),
                        help="MLflow tracking URI (default: $MLFLOW_TRACKING_URI or http://localhost:5000)")
    parser.add_argument("--alias", default=DEFAULT_ALIAS,
                        help="Alias to point at the new version (default: production)")
    parser.add_argument("--prompt", required=True, metavar="AGENT_ID",
                        help="agent id whose seeds/agents/<id>.yaml system_prompt is registered")
    args = parser.parse_args(argv)

    name = args.prompt
    template = _agent_prompt(name)
    try:
        import mlflow

        mlflow.set_tracking_uri(args.tracking_uri)
        from mlflow.genai import register_prompt, set_prompt_alias

        version = register_prompt(
            name=name,
            template=template,
            commit_message=f"{name} system prompt (from seeds/agents/{name}.yaml)",
            tags={"agent": name, "role": "system"},
        )
        set_prompt_alias(name, args.alias, version.version)
        print(f"Registered prompt '{name}' version {version.version} (alias '{args.alias}').")
        print(f"View it at {args.tracking_uri.rstrip('/')}/#/prompts/{name}")
    except Exception as exc:  # noqa: BLE001 — server down, bad URI, etc.
        print(f"ERROR: could not register prompt in MLflow at {args.tracking_uri}: {exc}")
        print("Start the MLflow 3.x server first "
              "(docker compose --profile observability up -d mlflow),")
        print("or pass --tracking-uri sqlite:///tmp/mlflow-test/mlflow.db for a local backend.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
