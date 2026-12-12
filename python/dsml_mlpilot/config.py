"""``mlpilot.yaml`` parsing without third-party dependencies.

Implements the same YAML subset as the Rust ``dsml::config`` module: nested block mappings,
block sequences of scalars, inline ``[a, b]`` sequences, scalars and ``#`` comments. Anchors,
tags, block scalars and multi-document streams are rejected instead of guessed at. If PyYAML is
installed it is *not* used, so both implementations accept exactly the same files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

MAX_BYTES = 1 << 20
MAX_DEPTH = 32


class ConfigError(ValueError):
    pass


def _scalar(raw: str) -> Any:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        return s[1:-1]
    if s in ("", "~", "null", "Null", "NULL"):
        return None
    if s in ("true", "True", "TRUE", "yes", "on"):
        return True
    if s in ("false", "False", "FALSE", "no", "off"):
        return False
    try:
        f = float(s)
    except ValueError:
        return s
    return int(f) if f.is_integer() and "." not in s and "e" not in s.lower() else f


def _strip_comment(line: str) -> str:
    in_s = in_d = False
    for i, c in enumerate(line):
        if c == "'" and not in_d:
            in_s = not in_s
        elif c == '"' and not in_s:
            in_d = not in_d
        elif c == "#" and not in_s and not in_d and (i == 0 or line[i - 1] == " "):
            return line[:i]
    return line


def _value(raw: str) -> Any:
    s = raw.strip()
    if s.startswith("["):
        if not s.endswith("]"):
            raise ConfigError("unterminated flow sequence")
        inner = s[1:-1]
        return [] if not inner.strip() else [_scalar(p) for p in inner.split(",")]
    if s[:1] in ("{", "&", "*", "!", "|", ">"):
        raise ConfigError(f"YAML feature not supported in mlpilot.yaml: {s!r}")
    return _scalar(s)


def parse_yaml(src: str) -> Any:
    if len(src.encode()) > MAX_BYTES:
        raise ConfigError("YAML file exceeds 1 MiB")
    lines: List[Tuple[int, str, int]] = []
    for no, line in enumerate(src.splitlines(), 1):
        lead = line[: len(line) - len(line.lstrip())]
        if "\t" in lead:
            raise ConfigError(f"line {no}: tabs are not allowed for indentation")
        t = _strip_comment(line).rstrip()
        if not t.strip():
            continue
        if t.strip() in ("---", "..."):
            if not lines:
                continue
            raise ConfigError("multi-document YAML is not supported")
        lines.append((len(t) - len(t.lstrip()), t.lstrip(), no))
    pos = [0]
    value = _block(lines, pos, 0, 0)
    if pos[0] != len(lines):
        raise ConfigError(f"line {lines[pos[0]][2]}: unexpected indentation")
    return value


def _block(lines, pos, indent, depth):
    if depth > MAX_DEPTH:
        raise ConfigError("YAML nesting too deep")
    if pos[0] >= len(lines):
        return None
    if lines[pos[0]][1] == "-" or lines[pos[0]][1].startswith("- "):
        arr = []
        while pos[0] < len(lines) and lines[pos[0]][0] == indent and (lines[pos[0]][1] == "-" or lines[pos[0]][1].startswith("- ")):
            rest = lines[pos[0]][1][1:].strip()
            no = lines[pos[0]][2]
            pos[0] += 1
            if not rest:
                arr.append(_block(lines, pos, lines[pos[0]][0], depth + 1) if pos[0] < len(lines) and lines[pos[0]][0] > indent else None)
            elif ": " in rest or rest.endswith(":"):
                raise ConfigError(f"line {no}: mappings inside sequence items are not supported")
            else:
                arr.append(_value(rest))
        return arr
    out: Dict[str, Any] = {}
    while pos[0] < len(lines) and lines[pos[0]][0] == indent:
        _, text, no = lines[pos[0]]
        if ": " in text:
            k, v = text.split(": ", 1)
        elif text.endswith(":"):
            k, v = text[:-1], None
        else:
            raise ConfigError(f"line {no}: expected 'key: value'")
        key = str(_scalar(k))
        if key in out:
            raise ConfigError(f"line {no}: duplicate key {key!r}")
        pos[0] += 1
        if v is not None and v.strip():
            out[key] = _value(v)
        elif pos[0] < len(lines) and lines[pos[0]][0] > indent:
            out[key] = _block(lines, pos, lines[pos[0]][0], depth + 1)
        else:
            out[key] = None
    if pos[0] < len(lines) and lines[pos[0]][0] > indent:
        raise ConfigError(f"line {lines[pos[0]][2]}: unexpected indentation")
    return out


@dataclass
class MLPilotConfig:
    data_path: str
    target: str
    project: str = "mlpilot"
    backend: str = "dsml"
    task: str = "auto"
    model: str = "AutoML"
    params: Dict[str, Any] = field(default_factory=dict)
    cv_folds: int = 5
    scoring: Optional[str] = None
    model_path: Optional[str] = None
    sign: bool = False

    @classmethod
    def from_yaml(cls, src: str) -> "MLPilotConfig":
        j = parse_yaml(src) or {}
        if not isinstance(j, dict):
            raise ConfigError("mlpilot.yaml must be a mapping")

        def get(*path, default=None):
            cur: Any = j
            for p in path:
                if not isinstance(cur, dict) or p not in cur:
                    return default
                cur = cur[p]
            return cur if cur is not None else default

        backend = str(get("backend", default="dsml")).lower()
        aliases = {"dsml": "dsml", "rust": "dsml", "sklearn": "sklearn", "scikit-learn": "sklearn"}
        if backend not in aliases:
            raise ConfigError(f"unknown backend {backend!r} (expected dsml or sklearn)")
        data_path, target = get("data", "path"), get("data", "target")
        if not data_path or not target:
            raise ConfigError("mlpilot.yaml: data.path and data.target are required")
        params = get("model", "params", default={}) or {}
        if not isinstance(params, dict):
            raise ConfigError("model.params must be a mapping")
        return cls(
            data_path=str(data_path),
            target=str(target),
            project=str(get("project", default="mlpilot")),
            backend=aliases[backend],
            task=str(get("task", default="auto")),
            model=str(get("model", "name", default="AutoML")),
            params=params,
            cv_folds=int(get("evaluation", "cv_folds", default=5)),
            scoring=get("evaluation", "scoring"),
            model_path=get("output", "model_path"),
            sign=bool(get("output", "sign", default=False)),
        )

    @classmethod
    def load(cls, path: str) -> "MLPilotConfig":
        with open(path, encoding="utf-8") as f:
            return cls.from_yaml(f.read())
