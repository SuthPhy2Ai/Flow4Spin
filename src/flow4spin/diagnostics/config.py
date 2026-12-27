"""Runtime diagnostic switch for Flow4Spin (`test == on` vs default `test == false`).

Controls all audit/verification hooks across core solver, dataset loader,
certificate verifier, and provenance guard.

Default is strictly OFF (`test == false`) so normal production runs incur zero overhead.
Activate via:
  - Environment variable: `FLOW4SPIN_TEST=on` (or `FLOW4SPIN_TEST_MODE=on`)
  - CLI flag: `--test on`
  - Python API: `set_test_mode("on")` or `with test_mode_context("on"): ...`
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from typing import Iterator

_TRUE_TOKENS = {"on", "true", "1", "yes"}
_FALSE_TOKENS = {"false", "off", "0", "no", ""}

_OVERRIDE_STATE: bool | None = None


def _parse_flag(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    tok = str(value).strip().lower()
    if tok in _TRUE_TOKENS:
        return True
    if tok in _FALSE_TOKENS:
        return False
    raise ValueError(
        f"Invalid test mode value {value!r}; expected 'on' or 'false' (default)."
    )


def is_test_mode() -> bool:
    """Return True iff diagnostic test mode is active (`test == on`). Default: False."""
    if _OVERRIDE_STATE is not None:
        return _OVERRIDE_STATE
    env_val = os.environ.get("FLOW4SPIN_TEST", os.environ.get("FLOW4SPIN_TEST_MODE", "false"))
    return _parse_flag(env_val)


def test_mode_label() -> str:
    """Return canonical string label `'on'` or `'false'`."""
    return "on" if is_test_mode() else "false"


def set_test_mode(mode: str | bool = "false") -> bool:
    """Set process-wide diagnostic mode (`'on'` or `'false'`)."""
    global _OVERRIDE_STATE
    enabled = _parse_flag(mode)
    _OVERRIDE_STATE = enabled
    os.environ["FLOW4SPIN_TEST"] = "on" if enabled else "false"
    return enabled


@contextmanager
def test_mode_context(mode: str | bool = "on") -> Iterator[bool]:
    """Temporarily set diagnostic test mode inside a context manager."""
    global _OVERRIDE_STATE
    prev_override = _OVERRIDE_STATE
    prev_env = os.environ.get("FLOW4SPIN_TEST")
    try:
        yield set_test_mode(mode)
    finally:
        _OVERRIDE_STATE = prev_override
        if prev_env is None:
            os.environ.pop("FLOW4SPIN_TEST", None)
        else:
            os.environ["FLOW4SPIN_TEST"] = prev_env
