"""Read ``config.yaml`` with no YAML dependency.

Arc Ops is standard library only, so the config reader is a small parser for
the subset the file actually uses: two-space nesting, scalars, and inline
lists. That is a deliberate constraint, not a flex -- an operations toolkit you
cannot install on a locked-down box is an operations toolkit you will not use
during the incident it was written for.

Anything the parser does not understand raises. A config reader that silently
skips a line it cannot parse is how a cost cap ends up not applied.
"""

from __future__ import annotations

import io
import os
import re
from typing import Any

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "config.yaml")

_SCALAR_INT = re.compile(r"^-?\d+$")
_SCALAR_FLOAT = re.compile(r"^-?\d+\.\d+$")


class ConfigError(ValueError):
    """The config file said something this parser will not guess at."""


def _scalar(text: str) -> Any:
    text = text.strip()
    if text.startswith("#"):
        return None
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        return [] if not inner else [_scalar(p) for p in inner.split(",")]
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    low = text.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("null", "none", "~", ""):
        return None
    if _SCALAR_INT.match(text):
        return int(text)
    if _SCALAR_FLOAT.match(text):
        return float(text)
    return text


def loads(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        lead = line[: len(line) - len(line.lstrip())]
        if "\t" in lead:
            raise ConfigError("line %d indents with a tab" % lineno)
        indent = len(lead)
        body = line.strip()
        if ":" not in body:
            raise ConfigError("line %d is not a key: value pair -> %r" % (lineno, body))
        key, _, rest = body.partition(":")
        key = key.strip()
        rest = rest.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        if not stack:
            raise ConfigError("line %d dedents past the document root" % lineno)
        parent = stack[-1][1]
        if rest == "" or rest.startswith("#"):
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        elif rest == "{}":
            parent[key] = {}
        else:
            parent[key] = _scalar(rest.split("  #")[0])
    return root


def load(path: str = DEFAULT_PATH) -> dict[str, Any]:
    with io.open(path, encoding="utf-8") as fh:
        return loads(fh.read())
