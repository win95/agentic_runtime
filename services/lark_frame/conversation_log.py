"""Durable log of every bot turn (question, answer, outcome) in Postgres.

Raw material for later training/eval data: one row per turn in
``conversation_turns``, one row per Lark message the bot sent for that
turn in ``bot_messages``, and user feedback in ``turn_feedback``:

- ``reaction``: an emoji on a bot message (value = Lark emoji_type, e.g.
  THUMBSUP); removing it sets ``removed_at``. Reactions on messages that
  are not logged bot answers are ignored.
- ``comment``: a "Góp ý: …" message (value = the text), tied to the bot
  message it replies to, else to the sender's latest turn in that chat.
- ``button``: a choice button tapped on a bot card (value = the label).
- ``reset``: the user cleared the history (implicit "this went wrong").

Writes never block or break a reply: ``record()`` only enqueues; one
daemon thread writes, reconnects with backoff, drops a row after it fails
twice, and deletes rows older than the retention once a day. Empty
``LARK_CONVERSATION_LOG_URL`` = off (every call is a no-op).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger(__name__)

QUEUE_MAX = 2000
RETENTION_CHECK_SECONDS = 24 * 3600
TEXT_MAX = 100_000  # one answer/question; Lark caps a message far below this

SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS conversation_turns (
        id                bigserial PRIMARY KEY,
        created_at        timestamptz NOT NULL DEFAULT now(),
        bot               text NOT NULL,
        app               text NOT NULL,
        event             text NOT NULL,
        status            text NOT NULL,
        chat_id           text NOT NULL,
        chat_type         text,
        message_id        text NOT NULL,
        root_id           text,
        parent_id         text,
        thread_id         text,
        user_open_id      text,
        user_id           text,
        user_email        text,
        user_name         text,
        from_peer         boolean NOT NULL DEFAULT false,
        handoff_from      text,
        question          text NOT NULL,
        answer            text,
        run_id            text,
        latency_ms        integer,
        reply_message_ids text[] NOT NULL DEFAULT '{}'
    )
    """,
    "CREATE INDEX IF NOT EXISTS conversation_turns_created_at ON conversation_turns (created_at)",
    "CREATE INDEX IF NOT EXISTS conversation_turns_bot_created ON conversation_turns (bot, created_at)",
    "CREATE INDEX IF NOT EXISTS conversation_turns_user_email ON conversation_turns (user_email)",
    "CREATE INDEX IF NOT EXISTS conversation_turns_run_id ON conversation_turns (run_id)",
    """
    CREATE TABLE IF NOT EXISTS bot_messages (
        message_id  text PRIMARY KEY,
        turn_id     bigint NOT NULL REFERENCES conversation_turns(id) ON DELETE CASCADE,
        created_at  timestamptz NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX IF NOT EXISTS bot_messages_turn ON bot_messages (turn_id)",
    """
    CREATE TABLE IF NOT EXISTS turn_feedback (
        id            bigserial PRIMARY KEY,
        created_at    timestamptz NOT NULL DEFAULT now(),
        turn_id       bigint REFERENCES conversation_turns(id) ON DELETE CASCADE,
        kind          text NOT NULL,
        value         text,
        message_id    text,
        bot           text,
        app           text,
        chat_id       text,
        user_open_id  text,
        user_email    text,
        removed_at    timestamptz
    )
    """,
    "CREATE INDEX IF NOT EXISTS turn_feedback_turn ON turn_feedback (turn_id)",
    "CREATE INDEX IF NOT EXISTS turn_feedback_kind_created ON turn_feedback (kind, created_at)",
)

FEEDBACK_KINDS = ("reaction", "comment", "button", "reset")
FEEDBACK_COLUMNS = (
    "turn_id", "kind", "value", "message_id", "bot", "app", "chat_id",
    "user_open_id", "user_email",
)
INSERT_FEEDBACK = (
    f"INSERT INTO turn_feedback ({', '.join(FEEDBACK_COLUMNS)}) "
    f"VALUES ({', '.join(['%s'] * len(FEEDBACK_COLUMNS))})"
)
# A bot message belongs to the app that sent it: with both bots in one
# group, Lark sends the same reaction to both apps, and only the sender's
# app may record it (the other would log a duplicate).
TURN_OF_MESSAGE = (
    "SELECT b.turn_id FROM bot_messages b JOIN conversation_turns t ON t.id = b.turn_id "
    "WHERE b.message_id = %s AND (%s::text IS NULL OR t.app = %s)"
)
LATEST_TURN = (
    "SELECT id FROM conversation_turns WHERE bot = %s AND chat_id = %s "
    "AND user_open_id = %s ORDER BY id DESC LIMIT 1"
)
REMOVE_REACTION = (
    "UPDATE turn_feedback SET removed_at = now() WHERE kind = 'reaction' "
    "AND message_id = %s AND user_open_id = %s AND value = %s AND removed_at IS NULL "
    "AND (%s::text IS NULL OR app = %s)"
)

COLUMNS = (
    "bot", "app", "event", "status", "chat_id", "chat_type", "message_id",
    "root_id", "parent_id", "thread_id", "user_open_id", "user_id",
    "user_email", "user_name", "from_peer", "handoff_from", "question",
    "answer", "run_id", "latency_ms", "reply_message_ids",
)

INSERT_TURN = (
    f"INSERT INTO conversation_turns ({', '.join(COLUMNS)}) "
    f"VALUES ({', '.join(['%s'] * len(COLUMNS))}) RETURNING id"
)
INSERT_MESSAGE = (
    "INSERT INTO bot_messages (message_id, turn_id) VALUES (%s, %s) "
    "ON CONFLICT (message_id) DO NOTHING"
)
DELETE_OLD = "DELETE FROM conversation_turns WHERE created_at < now() - make_interval(days => %s)"
DELETE_OLD_FEEDBACK = "DELETE FROM turn_feedback WHERE created_at < now() - make_interval(days => %s)"


def _clip(value, limit: int = TEXT_MAX):
    if value is None:
        return None
    text = str(value)
    return text[:limit]


def turn_row(**fields) -> dict:
    """Service call: one turn as a column dict (unknown keys dropped)."""
    row = {name: fields.get(name) for name in COLUMNS}
    row["from_peer"] = bool(row["from_peer"])
    row["reply_message_ids"] = [str(m) for m in (row["reply_message_ids"] or []) if m]
    row["question"] = _clip(row["question"] or "")
    row["answer"] = _clip(row["answer"])
    for name in COLUMNS:
        if name not in ("from_peer", "reply_message_ids", "latency_ms", "question", "answer"):
            row[name] = _clip(row[name], 500) if row[name] not in (None, "") else None
    for name in ("bot", "app", "event", "status", "chat_id", "message_id"):
        row[name] = row[name] or ""
    return row


class ConversationLog:
    """Service call: async, fail-safe writer of conversation turns."""

    def __init__(self, url: str, retention_days: int = 180, connect=None):
        self.url = (url or "").strip()
        self.retention_days = max(0, int(retention_days or 0))
        self._connect = connect  # tests / alternative drivers
        self._queue: queue.Queue = queue.Queue(maxsize=QUEUE_MAX)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._conn = None
        self._last_retention = 0.0
        self._dropped = 0

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def record(self, **fields) -> None:
        """Router call: queue one turn; never raises, never blocks."""
        if not self.enabled:
            return
        try:
            self._queue.put_nowait(("turn", turn_row(**fields)))
        except queue.Full:
            self._dropped += 1
            if self._dropped == 1 or self._dropped % 100 == 0:
                logger.warning("conversation log queue full: %d turns dropped", self._dropped)
            return
        except Exception as exc:  # noqa: BLE001 — logging must not break a reply
            logger.warning("conversation log: bad turn skipped: %s", exc)
            return
        self._ensure_thread()

    def feedback(
        self,
        kind: str,
        *,
        value: str = "",
        message_id: str = "",
        bot: str = "",
        app: str = "",
        chat_id: str = "",
        user_open_id: str = "",
        user_email: str = "",
        removed: bool = False,
    ) -> None:
        """Router call: queue one feedback signal; never raises, never blocks."""
        if not self.enabled or kind not in FEEDBACK_KINDS:
            return
        item = {
            "kind": kind,
            "value": _clip(value, 4000) or None,
            "message_id": message_id or None,
            "bot": bot or None,
            "app": app or None,
            "chat_id": chat_id or None,
            "user_open_id": user_open_id or None,
            "user_email": user_email or None,
            "removed": bool(removed),
        }
        try:
            self._queue.put_nowait(("feedback", item))
        except queue.Full:
            self._dropped += 1
            return
        self._ensure_thread()

    # ---- writer thread -------------------------------------------------

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._run, daemon=True, name="conversation-log")
            self._thread.start()

    def _run(self) -> None:
        backoff = 1.0
        while True:
            kind, item = self._queue.get()
            for attempt in (1, 2):
                try:
                    conn = self._connection()
                    if kind == "turn":
                        self._write(conn, item)
                    else:
                        self._write_feedback(conn, item)
                    self._maybe_purge(conn)
                    backoff = 1.0
                    break
                except Exception as exc:  # noqa: BLE001 — keep the thread alive
                    self._close()
                    if attempt == 2:
                        logger.warning("conversation log: %s dropped after retry: %s", kind, exc)
                    else:
                        time.sleep(backoff)
                        backoff = min(backoff * 2, 30.0)

    def _connection(self):
        if self._conn is not None and not getattr(self._conn, "closed", False):
            return self._conn
        connect = self._connect or _psycopg_connect
        try:
            conn = connect(self.url)
        except Exception as exc:  # noqa: BLE001
            if "does not exist" not in str(exc):
                raise
            _create_database(self.url, connect)
            conn = connect(self.url)
        with conn.cursor() as cur:
            for stmt in SCHEMA:
                cur.execute(stmt)
        conn.commit()
        self._conn = conn
        logger.info("conversation log: connected (retention %s days)", self.retention_days or "∞")
        return conn

    def _write(self, conn, row: dict) -> None:
        with conn.cursor() as cur:
            cur.execute(INSERT_TURN, [row[name] for name in COLUMNS])
            turn_id = cur.fetchone()[0]
            for mid in row["reply_message_ids"]:
                cur.execute(INSERT_MESSAGE, (mid, turn_id))
        conn.commit()

    def _write_feedback(self, conn, fb: dict) -> None:
        with conn.cursor() as cur:
            if fb["removed"]:
                cur.execute(
                    REMOVE_REACTION,
                    (fb["message_id"], fb["user_open_id"], fb["value"], fb["app"], fb["app"]),
                )
                conn.commit()
                return
            turn_id = None
            if fb["message_id"]:
                cur.execute(TURN_OF_MESSAGE, (fb["message_id"], fb["app"], fb["app"]))
                found = cur.fetchone()
                turn_id = found[0] if found else None
            if turn_id is None and fb["kind"] in ("reaction", "button"):
                conn.rollback()  # not on a logged bot answer: not feedback
                return
            if turn_id is None and fb["bot"] and fb["chat_id"] and fb["user_open_id"]:
                cur.execute(LATEST_TURN, (fb["bot"], fb["chat_id"], fb["user_open_id"]))
                found = cur.fetchone()
                turn_id = found[0] if found else None
            if turn_id is None and fb["kind"] == "reset":
                conn.rollback()
                return
            cur.execute(INSERT_FEEDBACK, [turn_id] + [fb[c] for c in FEEDBACK_COLUMNS[1:]])
        conn.commit()

    def _maybe_purge(self, conn) -> None:
        if not self.retention_days:
            return
        now = time.monotonic()
        if self._last_retention and now - self._last_retention < RETENTION_CHECK_SECONDS:
            return
        self._last_retention = now
        with conn.cursor() as cur:
            cur.execute(DELETE_OLD, (self.retention_days,))
            removed = cur.rowcount
            # Comments with no turn are not removed by the cascade.
            cur.execute(DELETE_OLD_FEEDBACK, (self.retention_days,))
        conn.commit()
        if removed:
            logger.info("conversation log: removed %d turns older than %d days", removed, self.retention_days)

    def _close(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass


def _psycopg_connect(url: str):
    import psycopg  # lazy: the frame runs without it when the log is off

    return psycopg.connect(url, connect_timeout=5)


def _create_database(url: str, connect) -> None:
    """Service call: CREATE DATABASE for the log's own db (first start)."""
    parts = urlsplit(url)
    name = parts.path.lstrip("/")
    if not name or not name.replace("_", "").isalnum():
        raise ValueError(f"conversation log: unsafe database name {name!r}")
    admin = connect(urlunsplit(parts._replace(path="/postgres")))
    try:
        admin.autocommit = True
        with admin.cursor() as cur:
            cur.execute(f'CREATE DATABASE "{name}"')
        logger.info("conversation log: created database %s", name)
    finally:
        admin.close()
