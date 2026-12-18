"""Text files are read and written as UTF-8 everywhere, so Arabic survives Windows' default encoding."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_text_io_names_its_encoding() -> None:
    missing = []
    for path in [*ROOT.glob("src/**/*.py"), *ROOT.glob("demo/*.py"), *ROOT.glob("scripts/*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"read_text", "write_text"}
                and not any(k.arg == "encoding" for k in node.keywords)
            ):
                missing.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not missing, missing
