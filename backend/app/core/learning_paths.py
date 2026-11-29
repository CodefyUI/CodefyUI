"""Learning Paths: an ordered curriculum over the built-in examples.

The data lives in ``examples/learning_paths.json`` (tracked, next to the
examples it points at). Every user-visible text is an object with an ``en``
and a ``zh-TW`` entry. The file is validated on every read; a file that is
missing, unreadable or fails the schema yields an empty list and a logged
warning, so a typo in the curriculum never takes the gallery down.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

logger = logging.getLogger(__name__)

LANGUAGES = ("en", "zh-TW")
LEVELS = ("beginner", "intermediate", "advanced")
# Both are applied with ``fullmatch``: ``$`` with ``match`` also accepts a
# trailing newline, and "gpu\n" is a different progress key and requirement
# from "gpu".
_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
#: What a lesson may declare it needs beyond the built-in nodes and bundled data.
REQUIREMENT = re.compile(r"download|gpu|plugin:[A-Za-z0-9_.-]{1,64}")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Text(_Strict):
    """One string in both languages; neither may be blank."""

    en: str = Field(min_length=1, max_length=600)
    zh_TW: str = Field(alias="zh-TW", min_length=1, max_length=600)

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @field_validator("en", "zh_TW")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class Check(_Strict):
    q: Text
    a: Text


def _check_id(value: str) -> str:
    if not _ID.fullmatch(value):
        raise ValueError(f"invalid id {value!r}")
    return value


class Lesson(_Strict):
    id: str
    example: str = Field(min_length=1, max_length=200)
    title: Text
    objectives: List[Text] = Field(min_length=2, max_length=3)
    try_: List[Text] = Field(alias="try", min_length=2, max_length=3)
    check: List[Check] = Field(min_length=1, max_length=2)
    requires: List[str] = Field(default_factory=list, max_length=4)

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return _check_id(value)

    @field_validator("example")
    @classmethod
    def _relative_path(cls, value: str) -> str:
        # Forward slashes only, no empty, "." or ".." part, and no colon: a
        # colon is how Windows spells a drive ("C:/x", and the drive-relative
        # "C:x") and an NTFS stream, and no example folder has one. Read on
        # Windows, "C:/outside" joined to the examples folder is C:/outside.
        parts = value.split("/")
        if (value.startswith(("/", "\\")) or "\\" in value or ":" in value
                or any(p in ("", ".", "..") for p in parts)):
            raise ValueError(f"example must be a relative path: {value!r}")
        return value

    @field_validator("requires")
    @classmethod
    def _requirements(cls, value: List[str]) -> List[str]:
        for item in value:
            if not REQUIREMENT.fullmatch(item):
                raise ValueError(f"unknown requirement {item!r}")
        return value


class LearningPath(_Strict):
    id: str
    level: str
    title: Text
    summary: Text
    lessons: List[Lesson] = Field(min_length=1, max_length=12)

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return _check_id(value)

    @field_validator("level")
    @classmethod
    def _level(cls, value: str) -> str:
        if value not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        return value


class LearningPathsFile(_Strict):
    version: int = Field(ge=1, le=1)
    paths: List[LearningPath] = Field(max_length=20)

    @field_validator("paths")
    @classmethod
    def _unique_ids(cls, paths: List[LearningPath]) -> List[LearningPath]:
        path_ids = [p.id for p in paths]
        if len(set(path_ids)) != len(path_ids):
            raise ValueError("path ids must be unique")
        lesson_ids = [lesson.id for p in paths for lesson in p.lessons]
        # Progress is stored per lesson id, so two lessons sharing one would
        # tick each other off.
        if len(set(lesson_ids)) != len(lesson_ids):
            raise ValueError("lesson ids must be unique across all paths")
        return paths


def parse_learning_paths(raw: Any) -> LearningPathsFile:
    """Validate *raw* (already JSON-decoded). Raises ``ValidationError``."""
    return LearningPathsFile.model_validate(raw)


def _inside_examples(examples_dir: Path, example: str) -> bool:
    """True when *example* has a ``graph.json`` that resolves inside *examples_dir*.

    The validator already refuses anything but a plain relative path; this
    also refuses one that a symlink inside the folder carries outside it.
    """
    graph = examples_dir / example / "graph.json"
    try:
        if not graph.is_file():
            return False
        graph.resolve().relative_to(examples_dir.resolve())
    except (OSError, ValueError):
        return False
    return True


def load_learning_paths(file: Path, examples_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The validated paths from *file* as plain dicts, or ``[]`` with a warning.

    With *examples_dir*, a lesson whose example has no ``graph.json`` there is
    dropped (logged), and a path left with no lessons is dropped with it: a
    card that opens onto "Example not found" teaches nothing.
    """
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.warning("learning paths file not found: %s", file)
        return []
    except (OSError, ValueError) as exc:
        logger.warning("learning paths file unreadable (%s): %s", file, exc)
        return []
    try:
        parsed = parse_learning_paths(raw)
    except ValidationError as exc:
        logger.warning("learning paths file failed validation (%s): %s", file, exc)
        return []

    out: List[Dict[str, Any]] = []
    for path in parsed.paths:
        lessons = []
        for lesson in path.lessons:
            if examples_dir is not None and not _inside_examples(examples_dir, lesson.example):
                logger.warning(
                    "learning path %s: lesson %s points at a missing example %s",
                    path.id, lesson.id, lesson.example,
                )
                continue
            lessons.append(lesson.model_dump(by_alias=True))
        if lessons:
            entry = path.model_dump(by_alias=True)
            entry["lessons"] = lessons
            out.append(entry)
    return out
