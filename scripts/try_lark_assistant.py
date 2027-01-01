"""Try Lark_Assistant's web search and research in a terminal, in one command.

    python scripts/try_lark_assistant.py                     # chat
    python scripts/try_lark_assistant.py "câu 1" "câu 2"     # ask and exit

The real bot code (lark-frame, chat turn, research graph, seeds) runs in this
process. Only the outside is replaced: Lark is the terminal, the API and the
worker are function calls, a Lark Doc is a file. So it needs no Docker,
database or Lark app, just ANTHROPIC_API_KEY and TAVILY_API_KEY, and it calls
both services for real (about $0.002 a question, $0.02-0.05 a research).
Files and reading Lark data are not part of this sample.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import re
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("ANTHROPIC_API_KEY", "TAVILY_API_KEY")
BOT = "Lark_Assistant"


def load_keys(env_file: Path) -> None:
    """The two keys, and nothing else that could reach a running stack."""
    from dotenv import dotenv_values

    values = dotenv_values(env_file) if env_file.is_file() else {}
    for key in KEYS:
        os.environ[key] = os.environ.get(key) or values.get(key) or ""
        if not os.environ[key]:
            raise SystemExit(f"Thiếu {key}: đặt biến môi trường hoặc chỉ file bằng --env <.env>")
    os.environ.update(
        REDIS_URL="redis://127.0.0.1:1/0", MLFLOW_TRACKING_URI="", MLFLOW_DISABLE_AGENT_HINT="1"
    )


def load_seed(name: str) -> tuple[dict, SimpleNamespace]:
    """(mission, agent version) from the seed files, as the database would hold them."""
    import yaml

    mission = yaml.safe_load((ROOT / f"seeds/missions/{name}.yaml").read_text("utf-8"))
    agent = yaml.safe_load((ROOT / f"seeds/agents/{name}.yaml").read_text("utf-8"))
    mission["capabilities"] = ["web_research"]
    mission["execution"].pop("chat", None)
    version = SimpleNamespace(
        version=1, model=agent["model"], temperature=agent["temperature"],
        provider=agent["provider"], prompt_text=agent["system_prompt"],
        allowed_tools=agent["allowed_tools"],
    )
    return mission, version


def build_frame(out_dir: Path):
    """lark-frame with the terminal in place of Lark and functions in place of the API."""
    from runtime import chat
    from runtime.agent_node import version as agent_version
    from runtime.mission_graph import run_mission_async
    from services.lark_frame import deep_research, lark_cards, webhook
    from services.lark_frame import platform as lark
    from services.lark_frame.mausbot_context import HistoryStore

    chat_mission, chat_version = load_seed("lark_assistant")
    research_mission, research_version = load_seed("lark_research")
    runs: dict[str, dict] = {}

    def show(*_a, text: str, **_k) -> bool:
        print(f"\n\033[36m{BOT}:\033[0m {text}\n", flush=True)
        return True

    def ask(*_a, message: str, context: str, chat_id: str, **_k) -> dict:
        reply = asyncio.run(
            chat.run_chat(
                chat_mission, chat_version, message=message, context=context, chat_id=chat_id
            )
        )
        used = f", tìm web {len(reply.tools_used)} lần" if reply.tools_used else ""
        print(f"\033[90m(${reply.cost_usd:.4f}{used})\033[0m", flush=True)
        return {"reply": reply.text, "run_id": reply.run_id}

    def enqueue(*_a, input_data: dict, **_k) -> dict:
        run_id = f"try_{uuid.uuid4().hex[:8]}"
        runs[run_id] = {"status": "RUNNING"}

        def work() -> None:
            try:
                state = asyncio.run(run_mission_async(research_mission, input_data, run_id))
                errors = "; ".join(dict.fromkeys(state.get("errors") or []))
                runs[run_id] = {
                    "status": state["status"], "error": errors, "output": state.get("result") or {},
                }
            except Exception as exc:  # noqa: BLE001 — shown the way a failed run is
                runs[run_id] = {"status": "FAILED", "error": str(exc)}
            if runs[run_id].get("error"):
                print(f"\033[90m({runs[run_id]['error']})\033[0m", flush=True)

        threading.Thread(target=work, daemon=True).start()
        return {"execution_id": run_id}

    def save_doc(_state, _job, report: str) -> str:
        title = re.sub(r"[^\w-]+", "-", report.splitlines()[0].lstrip("# "))[:60].strip("-")
        path = out_dir / f"{time.strftime('%H%M%S')}-{title}.md"
        path.write_text(report, "utf-8")
        return str(path)

    async def pinned_version(_state, _agent_id):
        return agent_version.RunVersion(research_version, False)

    class History(HistoryStore):
        """The frame's history without Redis."""

        turns: list = []

        def load_block(self, bot, session_id):
            return self._render(self.turns)

        def store(self, bot, session_id, **turn):
            self.turns.append(turn)

    lark.chat, lark.enqueue, lark.send_or_reply_text = ask, enqueue, show
    lark.execution = lambda _u, _k, run_id, part="": runs[run_id]
    lark.push_follow_ups = lambda *_a, texts, **_k: print("  Gợi ý:", " | ".join(texts), flush=True)
    agent_version.resolve_run_version_async = pinned_version
    deep_research._create_doc = save_doc
    lark_cards.charts_as_text = lambda text: text

    state = webhook.FrameState(
        webhook.FrameConfig(
            app_id="try", app_secret="try", allow_all=True, bot_open_id="ou_bot",
            runtime_bots={BOT: "lark_assistant"}, research_mission="lark_research",
            follow_ups=True,
        )
    )
    state.history = History()
    state.log_event = lambda **_k: None

    def say(text: str) -> None:
        webhook._forward_turn(
            state, app=state.default_app, bot=BOT, chat_id="oc_try", message_id=uuid.uuid4().hex,
            text=text, identity={"display_name": "Bạn", "email": "ban@example.com"},
            session_id="try", extra={"chat_type": "p2p", "sender": {"open_id": "ou_try"}},
        )

    def wait() -> None:
        while deep_research._load(state):
            time.sleep(0.5)

    return say, wait


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("questions", nargs="*", help="hỏi lần lượt rồi thoát; trống = trò chuyện")
    parser.add_argument("--env", type=Path, default=ROOT / ".env", help="file .env có hai khoá API")
    parser.add_argument(
        "--out", type=Path, default=Path(tempfile.gettempdir()) / "lark-assistant-try",
        help="thư mục ghi báo cáo (thay cho Lark Docs)",
    )
    args = parser.parse_args()
    load_keys(args.env)
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)  # settings read ./.env
    logging.basicConfig(level=logging.ERROR)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    say, wait = build_frame(out_dir)
    logging.disable(logging.WARNING)  # no Redis here: the cost ledger says so on every call

    for question in args.questions:
        print(f"\033[33mBạn:\033[0m {question}", flush=True)
        say(question)
    if not args.questions:
        print("Nhắn cho bot. Ctrl+D: thoát sau khi nghiên cứu đang chạy xong; Ctrl+C: thoát ngay.")
        try:
            while True:
                if text := input("\033[33mBạn:\033[0m ").strip():
                    say(text)
        except EOFError:
            print()
    wait()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
