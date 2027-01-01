"""Skills — task playbooks the Deep Agent loads when relevant (Layer 4)."""

from __future__ import annotations

import logging
import pathlib
import re
from collections.abc import Iterable

import yaml

from runtime.skills.map_plan import SkillMap, parse_skill_map

logger = logging.getLogger(__name__)

# Backend path the native SkillsMiddleware reads from (see module docstring).
SKILLS_SOURCE = "/skills/"

# A skill is selected by keyword matching when this many of its distinct
# keywords appear in the mission + request text.
DEFAULT_THRESHOLD = 1

# Repo-root ``skills/`` directory (this file lives in runtime/skills/).
DEFAULT_SKILLS_DIR = pathlib.Path(__file__).resolve().parents[2] / "skills"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


def _normalize_token(token: str) -> str:
    """Lowercase singular form: "executions" -> "execution"."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokens(text: str) -> set[str]:
    """Lowercase word tokens of ``text``, singularized, length >= 2."""
    return {
        _normalize_token(t) for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2
    }


class Skill:
    """One parsed skill: frontmatter metadata + full file text."""

    def __init__(self, name: str, description: str, keywords: list[str], raw: str,
                 map: SkillMap | None = None):
        self.name = name
        self.description = description
        self.keywords = keywords
        self.raw = raw
        self.map = map

    @property
    def body(self) -> str:
        """Playbook markdown without the frontmatter block."""
        match = _FRONTMATTER_RE.match(self.raw)
        return self.raw[match.end():] if match else self.raw

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"Skill(name={self.name!r}, keywords={self.keywords!r})"


def _parse_keywords(value: object) -> list[str]:
    """Frontmatter ``keywords`` as a list or a space/comma-separated string."""
    if value is None:
        return []
    if isinstance(value, list):
        raw = [str(v) for v in value]
    else:
        raw = re.split(r"[\s,]+", str(value))
    seen: list[str] = []
    for token in _tokens(" ".join(raw)):
        if token not in seen:
            seen.append(token)
    return seen


_KNOWN_TOOLS_CACHE: set[str] | None = None
_KNOWN_TOOLS_TRIED = False


def reset_known_tools_cache() -> None:
    """Forget the cached registry snapshot."""
    global _KNOWN_TOOLS_CACHE, _KNOWN_TOOLS_TRIED
    _KNOWN_TOOLS_CACHE = None
    _KNOWN_TOOLS_TRIED = False


def _known_tool_names() -> set[str] | None:
    """Registered tool names for map validation, best-effort."""
    global _KNOWN_TOOLS_CACHE, _KNOWN_TOOLS_TRIED
    if _KNOWN_TOOLS_TRIED:
        return _KNOWN_TOOLS_CACHE
    _KNOWN_TOOLS_TRIED = True
    try:
        import runtime.tools  # noqa: F401  (registers built-in tools)
        from runtime.tools.registry import registry

        _KNOWN_TOOLS_CACHE = {entry.name for entry in registry.list()}
    except Exception as exc:  # noqa: BLE001 — validation is best-effort
        logger.debug("Skill map tool validation skipped: %s", exc)
        _KNOWN_TOOLS_CACHE = None
    return _KNOWN_TOOLS_CACHE


def _parse_skill_file(
    path: pathlib.Path,
    only: frozenset[str] | None = None,
    validate_tools: bool = True,
) -> Skill | None:
    """Parse one ``SKILL.md``; None (with a warning) when unusable."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning("Skipping skill %s: unreadable (%s)", path, exc)
        return None
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        logger.warning("Skipping skill %s: no YAML frontmatter found", path)
        return None
    try:
        frontmatter = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        logger.warning("Skipping skill %s: invalid YAML (%s)", path, exc)
        return None
    if not isinstance(frontmatter, dict):
        logger.warning("Skipping skill %s: frontmatter is not a mapping", path)
        return None
    name = str(frontmatter.get("name", "")).strip()
    description = str(frontmatter.get("description", "")).strip()
    if not name or not description:
        logger.warning("Skipping skill %s: missing required 'name'/'description'", path)
        return None
    if only is not None and name not in only:
        return None
    return Skill(
        name=name,
        description=description,
        keywords=_parse_keywords(frontmatter.get("keywords")),
        raw=raw,
        map=parse_skill_map(
            frontmatter,
            name,
            known_tools=_known_tool_names() if validate_tools else None,
        ),
    )


def load_skills(
    skills_dir: pathlib.Path | None = None,
    only: Iterable[str] | None = None,
    validate_tools: bool = True,
) -> list[Skill]:
    """Load every ``*/SKILL.md`` under ``skills_dir`` (sorted by name)."""
    directory = pathlib.Path(skills_dir) if skills_dir is not None else DEFAULT_SKILLS_DIR
    if not directory.is_dir():
        logger.debug("Skills directory %s not found; no skills loaded", directory)
        return []
    wanted = frozenset(str(n) for n in only) if only is not None else None
    skills: list[Skill] = []
    for path in sorted(directory.glob("*/SKILL.md")):
        skill = _parse_skill_file(path, wanted, validate_tools)
        if skill is not None:
            skills.append(skill)
    skills.sort(key=lambda s: s.name)
    return skills


def _match_text(mission: dict, input_data: dict) -> str:
    """Text the keyword matcher reads: mission identity + request."""
    parts = [
        mission.get("mission_id") or "",
        mission.get("objective") or "",
        " ".join(mission.get("capabilities") or []),
        " ".join(str(v) for v in (input_data or {}).values()),
    ]
    return " ".join(parts)


def select_skills(
    mission: dict,
    input_data: dict | None = None,
    skills: list[Skill] | None = None,
    threshold: int = DEFAULT_THRESHOLD,
) -> list[Skill]:
    """Select skills for one run, deterministically."""
    declared = mission.get("skills") or (mission.get("execution") or {}).get("skills") or []
    # A mission that declares its skills loads (and validates) only
    # those; keyword matching needs the whole catalog.
    available = (
        skills
        if skills is not None
        else load_skills(only=[str(n) for n in declared] if declared else None)
    )
    by_name = {skill.name: skill for skill in available}
    if declared:
        selected: list[Skill] = []
        for name in declared:
            skill = by_name.get(str(name))
            if skill is None:
                logger.warning(
                    "Mission %s declares unknown skill %r; skipping",
                    mission.get("mission_id"),
                    name,
                )
                continue
            selected.append(skill)
        logger.debug(
            "Skills for mission %s (declared): %s",
            mission.get("mission_id"),
            [s.name for s in selected],
        )
        return selected
    tokens = _tokens(_match_text(mission, input_data or {}))
    scored = [
        (skill, len(set(skill.keywords) & tokens)) for skill in available
    ]
    scored.sort(key=lambda item: (-item[1], item[0].name))
    selected = [skill for skill, score in scored if score >= threshold]
    logger.debug(
        "Skills for mission %s (matched): %s (scores=%s)",
        mission.get("mission_id"),
        [s.name for s in selected],
        {skill.name: score for skill, score in scored},
    )
    return selected


def skill_files_for_run(selected: list[Skill]) -> dict:
    """``files`` payload for ``agent.invoke``: the selected SKILL.md"""
    return {
        f"{SKILLS_SOURCE}{skill.name}/SKILL.md": {
            "content": skill.raw,
            "encoding": "utf-8",
        }
        for skill in selected
    }
