"""One meaning of "the same value" for checks, idempotency keys and replays (the independent review of 0.1.6: the
checks said 59 == 59.0, the stub keyed its effects by str() and saw "59" and "59.0" as two orders).

- `same` — the meaning of an argument: numbers compare by value without turning integers into floats (59 == 59.0,
  neighbouring large IDs differ); a boolean is never a number; a string is never a number.
- `key` — a hashable form with exactly the equality of `same`, for idempotency keys.
- `identical` — the exact JSON a record holds: same types everywhere (1 and 1.0 and true all differ), for checking a
  saved record against a replay of it.
"""

from __future__ import annotations

from typing import Any


def same(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return expected == actual   # Python compares int and float exactly, with no rounding of the int
    if isinstance(expected, dict) and isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(same(v, actual[k]) for k, v in expected.items())
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(same(e, a) for e, a in zip(expected, actual))
    return type(expected) is type(actual) and expected == actual


def key(value: Any) -> Any:
    """Equal under `same` <=> equal keys. An integral float becomes the int it equals exactly (59.0 -> 59)."""
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, float) and value.is_integer():
        return ("num", int(value))
    if isinstance(value, (int, float)):
        return ("num", value)
    if isinstance(value, str):
        return ("str", value)
    if value is None:
        return ("null",)
    if isinstance(value, list):
        return ("list", tuple(key(v) for v in value))
    if isinstance(value, dict):
        return ("dict", tuple(sorted((k, key(v)) for k, v in value.items())))
    return ("other", repr(value))


def identical(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(identical(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(identical(x, y) for x, y in zip(a, b))
    return a == b


def first_difference(a: Any, b: Any, path: str = "") -> str:
    """Where two JSON values stop being identical, for a diagnostic that names the field."""
    if type(a) is not type(b):
        return f"{path or 'the value'}: {type(a).__name__} {a!r} vs {type(b).__name__} {b!r}"
    if isinstance(a, dict):
        for k in sorted(a.keys() | b.keys()):
            if k not in a or k not in b:
                return f"{path}.{k}: present on one side only"
            d = first_difference(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return ""
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path or 'the list'}: {len(a)} vs {len(b)} items"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return ""
    return "" if a == b else f"{path or 'the value'}: {a!r} vs {b!r}"
