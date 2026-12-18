"""The hosted demo installs demo/requirements.txt; its pins must match uv.lock (what CI tests)."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[2]


def _norm(name: str) -> str:
    return name.lower().replace("_", "-")


def test_demo_requirements_match_lockfile() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {_norm(p["name"]): p["version"] for p in lock["package"]}
    pins = [
        line.split("==")
        for line in (ROOT / "demo" / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert pins
    for name, version in pins:
        assert locked.get(_norm(name)) == version, (
            f"{name}=={version}, uv.lock has {locked.get(_norm(name))}"
        )
