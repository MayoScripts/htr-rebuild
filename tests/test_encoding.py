"""Guard: every text file read/write must name its encoding.

Windows Python defaults to cp1252, which can't encode Devanagari, so a missing
encoding= crashes on the Zephyrus while passing on macOS/Linux (UTF-8 default).
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_METHODS = {"write_text", "read_text", "open"}


def _needs_encoding(call: ast.Call) -> bool:
    f = call.func
    if isinstance(f, ast.Name) and f.id == "open":
        mode = call.args[1] if len(call.args) > 1 else None
    elif isinstance(f, ast.Attribute) and f.attr in TEXT_METHODS:
        if isinstance(f.value, ast.Name) and f.value.id == "Image":
            return False  # PIL images are binary
        mode = call.args[0] if f.attr == "open" and call.args else None
    else:
        return False
    if isinstance(mode, ast.Constant) and "b" in str(mode.value):
        return False  # binary mode needs no encoding
    return not any(k.arg == "encoding" for k in call.keywords)


def test_all_text_io_specifies_encoding():
    offenders = []
    for path in sorted((ROOT / "htr").rglob("*.py")) + sorted((ROOT / "tests").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _needs_encoding(node):
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not offenders, "text I/O without encoding=: " + ", ".join(offenders)
