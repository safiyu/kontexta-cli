"""SKILL.md discovery, pure-stdlib frontmatter parsing, and SDK skills_paths integration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(slots=True)
class SkillInfo:
    name: str
    description: str
    path: str          # Path to SKILL.md
    skill_dir: str     # Parent directory containing SKILL.md
    root_dir: str      # Skills root directory containing skill folders (passed to SDK skills_paths)
    source: str        # "project" | "global"


def _parse_frontmatter(text: str) -> dict[str, str]:
    """Pure-stdlib parser for simple YAML frontmatter (key: value) in SKILL.md."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    meta: dict[str, str] = {}
    current_key: Optional[str] = None
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if ":" in line and not line[0].isspace():
            key, val = line.split(":", 1)
            k = key.strip().lower()
            v = val.strip().strip('"').strip("'")
            if v in (">", "|", ">-", "|-"):
                current_key = k
                meta[k] = ""
            else:
                meta[k] = v
                current_key = k
        elif current_key and line[0].isspace():
            extra = line.strip()
            meta[current_key] = f"{meta[current_key]} {extra}".strip() if meta[current_key] else extra
    return meta


class SkillsManager:
    """Discovers project and global SKILL.md playbooks with mtime caching."""

    _cache: dict[tuple[str, str], tuple[tuple[tuple[str, int, int], ...], list[SkillInfo]]] = {}

    @classmethod
    def _candidate_roots(cls, root_dir: str = ".") -> list[tuple[str, Path]]:
        repo = Path(root_dir).resolve()
        home = Path.home()
        return [
            ("project", repo / ".agents" / "skills"),
            ("project", repo / ".gemini" / "skills"),
            ("global", home / ".gemini" / "skills"),
        ]

    @classmethod
    def _digest_roots(cls, roots: list[tuple[str, Path]]) -> tuple[tuple[str, int, int], ...]:
        entries: list[tuple[str, int, int]] = []
        for _, r in roots:
            if not r.is_dir():
                continue
            try:
                st = r.stat()
                entries.append((str(r), st.st_mtime_ns, st.st_size))
                for child in sorted(r.iterdir(), key=lambda p: p.name):
                    md = child / "SKILL.md"
                    if md.is_file():
                        mst = md.stat()
                        entries.append((str(md), mst.st_mtime_ns, mst.st_size))
            except OSError:
                continue
        return tuple(entries)

    @classmethod
    def discover(cls, root_dir: str = ".", force: bool = False) -> list[SkillInfo]:
        resolved_root = str(Path(root_dir).resolve())
        key = (resolved_root, str(Path.home()))
        roots = cls._candidate_roots(resolved_root)
        digest = cls._digest_roots(roots)
        if not force and key in cls._cache and cls._cache[key][0] == digest:
            return list(cls._cache[key][1])

        found: dict[str, SkillInfo] = {}
        for source, r in roots:
            if not r.is_dir():
                continue
            try:
                children = sorted(r.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                continue
            for child in children:
                if not child.is_dir():
                    continue
                md = child / "SKILL.md"
                if not md.is_file():
                    continue
                try:
                    text = md.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                meta = _parse_frontmatter(text)
                name = meta.get("name") or child.name
                desc = meta.get("description") or ""
                # Priority order: first seen wins (project overrides global)
                if name not in found:
                    found[name] = SkillInfo(
                        name=name,
                        description=desc,
                        path=str(md.resolve()),
                        skill_dir=str(child.resolve()),
                        root_dir=str(r.resolve()),
                        source=source,
                    )

        skills = list(found.values())
        cls._cache[key] = (digest, skills)
        return list(skills)

    @classmethod
    def skill_dirs(cls, root_dir: str = ".") -> list[str]:
        """Returns unique parent directories containing skill folders for SDK skills_paths."""
        skills = cls.discover(root_dir)
        dirs: list[str] = []
        seen: set[str] = set()
        for sk in skills:
            if sk.root_dir not in seen and os.path.isdir(sk.root_dir):
                seen.add(sk.root_dir)
                dirs.append(sk.root_dir)
        return dirs

    @classmethod
    def invalidate_cache(cls) -> None:
        cls._cache.clear()
