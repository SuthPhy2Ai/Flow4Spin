"""Strict R/W Permission Whitelist & Cryptographic Single-Source Data Provenance Guard.

Architecture (4 defense layers):
  1. Declarative Whitelist (`policy.json`): Only explicit core producer entrypoints
     (`train_flow4spin_ddp.py`, `build_synthetic_dataset.py`, `run_verified_benchmarks.py`)
     may write to `data/`, `checkpoints/`, or `provenance/`. Plotting and analysis scripts
     are strictly READ-ONLY on all scientific data AND all source code (`src/`, `scripts/`, `tests/`).
  2. Interpreter-Level Audit Hook (`sys.addaudithook`): `install_readonly_guard(__file__)`
     captures a 100% self-contained immutable closure (zero mutable module-global lookups
     for path/zone/mode helpers or stdlib refs) and intercepts CPython `open`, `os.remove`,
     `os.unlink`, `os.rename`, `os.replace`, `os.chmod`, `os.chown`, `os.chflags`, `os.lchflags`,
     `os.link`, `os.symlink`, `os.truncate` (path & raw fd), `os.mkdir`, `os.rmdir`, `os.utime`,
     `os.chdir`, `os.fchdir`, `os.putenv`, `os.unsetenv`, `os.system`, `os.posix_spawn`,
     `os.startfile`, `os.exec`, `os.spawn`, `os.fork`, `os.forkpty`, `subprocess.Popen`,
     `_winapi.CreateProcess`, `winreg.*`, and `shutil.*` (`copyfile`, `copytree`, `rmtree`,
     `copymode`, `copystat`, `chown`, `make_archive`, `unpack_archive`), PLUS wraps `os.open`,
     `posix.open`/`nt.open`, and Windows `nt._copyfile` (CopyFile2). Blocks ancestor-directory
     renames (`os.rename(repo/"data", ...)`), trailing-dot Windows filenames, `dir_fd` tricks,
     and env/executable/cwd subprocess escapes.
  3. OS-Level Read-Only Lock: Every data/checkpoint file written via `VerifiedDataStore`
     uses atomic temp-file + `os.replace` and is immediately locked read-only (`0o444` /
     Windows `FILE_ATTRIBUTE_READONLY`).
  4. Cryptographic Provenance Ledger (`provenance/DATA_PROVENANCE_MANIFEST.json`):
     Tracks SHA256, producer script (verified on explicit whitelist AND physically bound to a
     genuine loaded module frame on the active Python call stack, blocking `compile()`/`exec()`
     filename spoofing and detached threads), checkpoint SHA256, parameters, and UTC timestamp;
     read helpers verify SHA256 and return read-only NumPy arrays (`arr.flags.writeable = False`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.machinery
import inspect
import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import sys
import threading
import time
from typing import Any
from urllib.parse import unquote as _url_unquote
import uuid

import numpy as np

from flow4spin.diagnostics.config import is_test_mode, test_mode_label

_CASE_INSENSITIVE_FS = os.name == "nt" or sys.platform == "darwin"


class ProvenanceWriteViolationError(PermissionError):
    """Raised when a non-whitelisted script attempts to write/modify protected data or code."""


class ProvenanceIntegrityError(ValueError):
    """Raised when a data artifact fails SHA256 or provenance verification."""


def _default_repo_root() -> Path:
    here = Path(__file__).resolve()
    if len(here.parents) > 3:
        cand = here.parents[3]
        if (cand / "pyproject.toml").exists() or (cand / "provenance").exists():
            return cand
    cwd = Path.cwd().resolve()
    for p in (cwd, *cwd.parents):
        if (p / "pyproject.toml").exists() or (p / "provenance").exists():
            return p
    return here.parents[min(3, len(here.parents) - 1)]


def _load_policy() -> dict[str, Any]:
    policy_path = Path(__file__).resolve().parent / "policy.json"
    return json.loads(policy_path.read_text(encoding="utf-8"))


def _norm_key(rel: str) -> str:
    return rel.lower() if _CASE_INSENSITIVE_FS else rel


def _strip_win_extended_prefix(p: str) -> str:
    """Strip Windows extended-length / device path prefixes (`\\\\?\\`, `//?/`, `\\\\.\\`, `//./`)."""
    s = p.replace("\\", "/")
    low = s.lower()
    if low.startswith("//?/unc/"):
        return "//" + s[8:]
    if low.startswith("//?/") or low.startswith("//./"):
        return s[4:]
    return s


def _rel_posix(path: Path, repo_root: Path) -> str | None:
    try:
        p_s = _strip_win_extended_prefix(os.path.realpath(str(path))).rstrip("/")
        r_s = _strip_win_extended_prefix(os.path.realpath(str(repo_root))).rstrip("/")
    except OSError:
        p_s = _strip_win_extended_prefix(os.path.abspath(str(path))).rstrip("/")
        r_s = _strip_win_extended_prefix(os.path.abspath(str(repo_root))).rstrip("/")
    p_n = _norm_key(p_s)
    r_n = _norm_key(r_s)
    if p_n == r_n:
        return ""
    if p_n.startswith(r_n + "/"):
        return p_s[len(r_s) + 1 :]
    return None


def _matches_policy_rule(rel: str, rule: str) -> bool:
    """Exact file match for file rules; strict directory prefix match for trailing-'/' rules."""
    r_norm = _norm_key(rel)
    p_norm = _norm_key(rule)
    if p_norm.endswith("/"):
        return r_norm.startswith(p_norm)
    return r_norm == p_norm


def _coerce_path_arg(arg: Any) -> Path | None:
    if isinstance(arg, (str, bytes, bytearray, os.PathLike)):
        try:
            text = os.fsdecode(arg)
        except TypeError:
            return None
        return Path(text)
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _set_readonly(path: Path) -> None:
    if path.exists():
        os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def _set_writable(path: Path) -> None:
    if path.exists():
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


def _is_readonly(path: Path) -> bool:
    if not path.exists():
        return False
    mode = path.stat().st_mode
    if os.name == "nt":
        return (mode & stat.S_IWRITE) == 0
    return (mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)) == 0


def verify_caller_write_permission(
    caller_path: str | Path, *, repo_root: str | Path | None = None
) -> bool:
    """Return True iff `caller_path` is explicitly on the write whitelist and NOT read-only."""
    root = Path(repo_root).resolve() if repo_root else _default_repo_root()
    policy = _load_policy()
    rel = _rel_posix(Path(caller_path), root)
    if rel is None:
        return False
    for ro in policy.get("readonly_consumers", []):
        if _matches_policy_rule(rel, ro):
            return False
    for wl in policy.get("write_whitelist", []):
        if _matches_policy_rule(rel, wl):
            return True
    return False


def _is_in_zones(target: Path, repo_root: Path, zones: list[str], *, include_ancestors: bool = False) -> bool:
    rel = _rel_posix(target, repo_root)
    if rel is None:
        return False
    rel_n = _norm_key(rel)
    for zone in zones:
        z = _norm_key(zone.rstrip("/"))
        if rel_n == z or rel_n.startswith(z + "/"):
            return True
        if include_ancestors and (rel_n in ("", ".") or z.startswith(rel_n + "/")):
            return True
    return False


def _is_in_protected_zone(target: Path, repo_root: Path, policy: dict[str, Any]) -> bool:
    return _is_in_zones(target, repo_root, policy.get("protected_data_zones", []))


def _is_in_protected_code_zone(target: Path, repo_root: Path, policy: dict[str, Any]) -> bool:
    return _is_in_zones(target, repo_root, policy.get("protected_code_zones", []))


def _is_write_mode(mode: Any, flags: Any = None) -> bool:
    if isinstance(mode, str):
        return any(ch in mode for ch in ("w", "a", "x", "+"))
    if isinstance(flags, int):
        write_bits = (
            getattr(os, "O_WRONLY", 1)
            | getattr(os, "O_RDWR", 2)
            | getattr(os, "O_CREAT", 0)
            | getattr(os, "O_TRUNC", 0)
            | getattr(os, "O_APPEND", 0)
        )
        return bool(flags & write_bits)
    return False


# Closure-encapsulated private hook registry: no mutable module-level set can be
# pre-populated or cleared to skip/disable audit hooks.
def _build_private_registry() -> Any:
    _seen_keys: set[tuple[str, str, bool]] = set()
    _open_checkers: list[Any] = []
    _copyfile_checkers: list[Any] = []
    _win_createfile_checkers: list[Any] = []
    _win_createprocess_checkers: list[Any] = []
    _patched: dict[str, bool] = {"open": False, "copyfile": False, "winapi_ext": False, "sqlite3": False}
    _lock = threading.RLock()

    def _register(
        hook_key: tuple[str, str, bool],
        open_checker: Any,
        copyfile_checker: Any,
        win_createfile_checker: Any = None,
        win_createprocess_checker: Any = None,
    ) -> bool:
        with _lock:
            if hook_key in _seen_keys:
                return False
            _seen_keys.add(hook_key)
            _open_checkers.append(open_checker)
            _copyfile_checkers.append(copyfile_checker)
            if win_createfile_checker is not None:
                _win_createfile_checkers.append(win_createfile_checker)
            if win_createprocess_checker is not None:
                _win_createprocess_checkers.append(win_createprocess_checker)

            if not _patched["open"]:
                _orig_os_open = os.open
                _c_mods: list[Any] = []
                for _mname in ("posix", "nt"):
                    _m = sys.modules.get(_mname)
                    if _m is not None and hasattr(_m, "open"):
                        _c_mods.append(_m)

                def _guarded_os_open(
                    path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
                ) -> int:
                    for _chk in tuple(_open_checkers):
                        _chk(path, flags, dir_fd)
                    return _orig_os_open(path, flags, mode, dir_fd=dir_fd)

                os.open = _guarded_os_open  # type: ignore[assignment]
                for _m in _c_mods:
                    try:
                        setattr(_m, "open", _guarded_os_open)
                    except (AttributeError, TypeError):
                        pass
                _patched["open"] = True

            if not _patched["copyfile"]:
                _nt_mod = sys.modules.get("nt")
                if _nt_mod is not None and hasattr(_nt_mod, "_copyfile"):
                    _orig_nt_copyfile = _nt_mod._copyfile

                    def _guarded_nt_copyfile(src: Any, dst: Any, *a: Any, **kw: Any) -> Any:
                        for _chk in tuple(_copyfile_checkers):
                            _chk(dst, "nt._copyfile")
                        return _orig_nt_copyfile(src, dst, *a, **kw)

                    try:
                        _nt_mod._copyfile = _guarded_nt_copyfile  # type: ignore[attr-defined]
                    except (AttributeError, TypeError):
                        pass

                _winapi_mod = sys.modules.get("_winapi")
                if _winapi_mod is None and os.name == "nt":
                    try:
                        import _winapi as _winapi_mod  # type: ignore[no-redef]
                    except ImportError:
                        _winapi_mod = None
                if _winapi_mod is not None and hasattr(_winapi_mod, "CopyFile2"):
                    _orig_win_cf2 = _winapi_mod.CopyFile2

                    def _guarded_win_cf2(src: Any, dst: Any, *a: Any, **kw: Any) -> Any:
                        for _chk in tuple(_copyfile_checkers):
                            _chk(dst, "_winapi.CopyFile2")
                        return _orig_win_cf2(src, dst, *a, **kw)

                    try:
                        _winapi_mod.CopyFile2 = _guarded_win_cf2  # type: ignore[attr-defined]
                    except (AttributeError, TypeError):
                        pass

                if hasattr(shutil, "_copyfile_win32"):
                    _orig_scw = shutil._copyfile_win32  # type: ignore[attr-defined]

                    def _guarded_scw(src: Any, dst: Any, *a: Any, **kw: Any) -> Any:
                        for _chk in tuple(_copyfile_checkers):
                            _chk(dst, "shutil._copyfile_win32")
                        return _orig_scw(src, dst, *a, **kw)

                    try:
                        shutil._copyfile_win32 = _guarded_scw  # type: ignore[attr-defined]
                    except (AttributeError, TypeError):
                        pass

                _patched["copyfile"] = True

            if not _patched["winapi_ext"]:
                _winapi_mod2 = sys.modules.get("_winapi")
                if _winapi_mod2 is None and os.name == "nt":
                    try:
                        import _winapi as _winapi_mod2  # type: ignore[no-redef]
                    except ImportError:
                        _winapi_mod2 = None
                if _winapi_mod2 is not None and hasattr(_winapi_mod2, "CreateFile"):
                    _orig_win_cf = _winapi_mod2.CreateFile

                    def _guarded_win_cf(file_name: Any, desired_access: Any, *a: Any, **kw: Any) -> Any:
                        for _chk in tuple(_win_createfile_checkers):
                            _chk(file_name, desired_access, a, kw)
                        return _orig_win_cf(file_name, desired_access, *a, **kw)

                    try:
                        _winapi_mod2.CreateFile = _guarded_win_cf  # type: ignore[attr-defined]
                    except (AttributeError, TypeError):
                        pass
                if _winapi_mod2 is not None and hasattr(_winapi_mod2, "CreateProcess"):
                    _orig_win_cp = _winapi_mod2.CreateProcess

                    def _guarded_win_cp(*a: Any, **kw: Any) -> Any:
                        for _chk in tuple(_win_createprocess_checkers):
                            _chk(a, kw)
                        return _orig_win_cp(*a, **kw)

                    try:
                        _winapi_mod2.CreateProcess = _guarded_win_cp  # type: ignore[attr-defined]
                    except (AttributeError, TypeError):
                        pass
                _patched["winapi_ext"] = True

            if not _patched["sqlite3"]:
                try:
                    import sqlite3 as _sqlite3_mod
                except ImportError:
                    _sqlite3_mod = None  # type: ignore[assignment]
                if _sqlite3_mod is not None and hasattr(_sqlite3_mod, "connect"):
                    _orig_sq_connect = _sqlite3_mod.connect
                    _SQLITE_DENY = getattr(_sqlite3_mod, "SQLITE_DENY", 1)
                    _SQLITE_OK = getattr(_sqlite3_mod, "SQLITE_OK", 0)
                    _SQLITE_ATTACH = getattr(_sqlite3_mod, "SQLITE_ATTACH", 24)
                    _SQLITE_DETACH = getattr(_sqlite3_mod, "SQLITE_DETACH", 25)

                    def _sq_authorizer(action: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
                        del arg1, arg2, dbname, source
                        if action in (_SQLITE_ATTACH, _SQLITE_DETACH):
                            return _SQLITE_DENY
                        return _SQLITE_OK

                    class _GuardedSQLiteConnection(_sqlite3_mod.Connection):  # type: ignore[misc]
                        def __init__(self, *ca: Any, **ckw: Any) -> None:
                            super().__init__(*ca, **ckw)
                            super().set_authorizer(_sq_authorizer)

                        def set_authorizer(self, authorizer_callback: Any) -> None:
                            raise ProvenanceWriteViolationError(
                                "[RW-GUARD] Disabling SQLite authorizer (ATTACH guard) is forbidden in read-only mode!"
                            )

                    def _guarded_sq_connect(*a: Any, **kw: Any) -> Any:
                        kw["factory"] = _GuardedSQLiteConnection
                        return _orig_sq_connect(*a, **kw)

                    try:
                        _sqlite3_mod.connect = _guarded_sq_connect  # type: ignore[assignment]
                    except (AttributeError, TypeError):
                        pass
                    _c_sq = sys.modules.get("_sqlite3")
                    if _c_sq is not None and hasattr(_c_sq, "connect"):
                        try:
                            _c_sq.connect = _guarded_sq_connect  # type: ignore[attr-defined]
                        except (AttributeError, TypeError):
                            pass
                _patched["sqlite3"] = True
            return True

    return _register


_REGISTER_GUARD = _build_private_registry()


def install_readonly_guard(
    script_path: str | Path,
    *,
    repo_root: str | Path | None = None,
    allow_figure_subprocesses: bool = False,
) -> None:
    """Enforce kernel/interpreter-level read-only access to all scientific data and code zones.

    Intended for ALL plotting (`scripts/figures/*.py`) and analysis scripts.
    The installed CPython audit hook is 100% closure-encapsulated (zero mutable module-global
    lookups for path/zone/mode helpers) and blocks writes, deletes, renames (including
    ancestor-directory renames), links, truncations (path & raw fd), Windows CopyFile2
    (`shutil.copy2` / `nt._copyfile`), `dir_fd` workarounds, protected-extension writes
    (including Windows trailing-dot tricks), dangerous env mutation, and unauthorized
    subprocesses.
    """
    active_root_path = Path(repo_root).resolve() if repo_root else _default_repo_root()
    policy = _load_policy()
    active_script = _rel_posix(Path(script_path), active_root_path) or str(script_path)

    # Freeze ALL stdlib callables, constants, zones, and exception types inside local closure
    # variables so monkey-patching `rw_guard.*`, `os.*`, `sys.executable`, or `Path` CANNOT
    # disarm an already-installed guard!
    _is_nt = os.name == "nt"
    _case_ins = _is_nt or (sys.platform == "darwin")
    _realpath = os.path.realpath
    _abspath = os.path.abspath
    _getcwd = os.getcwd
    _fsdecode = os.fsdecode
    _isabs = os.path.isabs
    _join = os.path.join
    _basename = os.path.basename
    _splitext = os.path.splitext
    _pathsep = os.pathsep
    _environ = os.environ
    _shlex_split = shlex.split
    _PathLike = os.PathLike
    _isinstance = isinstance
    _str = str
    _bytes = bytes
    _bytearray = bytearray
    _int = int
    _tuple = tuple
    _list = list
    _dict = dict
    _any = any
    _len = len
    _exc_cls = ProvenanceWriteViolationError

    _write_bits = _int(
        getattr(os, "O_WRONLY", 1)
        | getattr(os, "O_RDWR", 2)
        | getattr(os, "O_CREAT", 0)
        | getattr(os, "O_TRUNC", 0)
        | getattr(os, "O_APPEND", 0)
    )

    def _c_norm_key(s: str) -> str:
        return s.lower() if _case_ins else s

    def _c_to_posix(p: str) -> str:
        s = p.replace("\\", "/")
        low = s.lower()
        if low.startswith("//?/unc/"):
            return "//" + s[8:]
        if low.startswith("//?/") or low.startswith("//./"):
            return s[4:]
        return s

    _root_real = _c_to_posix(_realpath(_str(active_root_path))).rstrip("/")
    _root_real_n = _c_norm_key(_root_real)
    _src_dir_real_n = _c_norm_key(_c_to_posix(_realpath(_join(_str(active_root_path), "src"))).rstrip("/"))
    _sys_exe_real_n = _c_norm_key(_c_to_posix(_realpath(sys.executable)))

    _data_zones = _tuple(_c_norm_key(z.rstrip("/")) for z in policy.get("protected_data_zones", []))
    _code_zones = _tuple(_c_norm_key(z.rstrip("/")) for z in policy.get("protected_code_zones", []))
    _protected_exts = frozenset(ext.lower() for ext in policy.get("protected_data_extensions", []))
    _allow_fig_subproc = bool(allow_figure_subprocesses)
    _is_diag_script = active_script.endswith("run_diagnostics.py")

    _strict_forbidden_env = frozenset(
        {
            "PYTHONSTARTUP",
            "PYTHONINSPECT",
            "PYTHONHOME",
            "PYTHONUSERBASE",
            "PYTHONEXECUTABLE",
            "PYTHONPLATLIBDIR",
            "LD_PRELOAD",
            "DYLD_INSERT_LIBRARIES",
        }
    )
    # Freeze user-site home directories and dynamic-linker paths at startup so HPC/conda
    # inherited LD_LIBRARY_PATH/DYLD_LIBRARY_PATH work cleanly while runtime tampering is blocked!
    _frozen_user_env_keys = frozenset(
        {
            "APPDATA",
            "HOME",
            "LOCALAPPDATA",
            "USERPROFILE",
            "PYTHONNOUSERSITE",
            "LD_LIBRARY_PATH",
            "DYLD_LIBRARY_PATH",
        }
    )
    _frozen_user_env = {k: _str(_environ.get(k, "")) for k in _frozen_user_env_keys}
    _frozen_pythonpath_entries = frozenset(
        _c_norm_key(_c_to_posix(_realpath(ent.strip())).rstrip("/"))
        for ent in _str(_environ.get("PYTHONPATH", "")).split(_pathsep)
        if ent.strip()
    ) | frozenset({_src_dir_real_n})
    _all_guarded_env = _strict_forbidden_env | frozenset({"PYTHONPATH"}) | _frozen_user_env_keys
    _unquote_fn = _url_unquote
    _dangerous_dlsym_prefixes = (
        "createfile",
        "deletefile",
        "movefile",
        "replacefile",
        "copyfile",
        "setfileattributes",
        "setfileinformation",
        "writefile",
        "openfile",
        "createhardlink",
        "createsymboliclink",
        "createprocess",
        "shellexecute",
        "winexec",
        "loadlibrary",
        "getprocaddress",
        "ldrgetprocedureaddress",
        "ldrloaddll",
        "ldrgetdllhandle",
        "rtlcreateuserprocess",
        "rtlcreateprocess",
        "ntcreatefile",
        "ntopenfile",
        "ntwritefile",
        "ntdeletefile",
        "ntsetinformationfile",
        "zwcreatefile",
        "zwopenfile",
        "zwwritefile",
        "zwdeletefile",
        "zwsetinformationfile",
        "sqlite3_open",
        "posix_spawn",
    )
    _dangerous_dlsym_exact = frozenset(
        {
            "open",
            "open64",
            "openat",
            "openat64",
            "_open",
            "_wopen",
            "_sopen",
            "_wsopen",
            "_sopen_s",
            "_wsopen_s",
            "creat",
            "creat64",
            "_creat",
            "_wcreat",
            "fopen",
            "fopen64",
            "fopen_s",
            "_wfopen",
            "_wfopen_s",
            "freopen",
            "dlsym",
            "dlopen",
            "syscall",
            "unlink",
            "unlinkat",
            "_unlink",
            "_wunlink",
            "remove",
            "_wremove",
            "rename",
            "renameat",
            "renameat2",
            "_wrename",
            "chmod",
            "fchmod",
            "_chmod",
            "_wchmod",
            "truncate",
            "ftruncate",
            "_chsize",
            "_chsize_s",
            "link",
            "linkat",
            "symlink",
            "symlinkat",
            "mkdir",
            "mkdirat",
            "_mkdir",
            "_wmkdir",
            "rmdir",
            "_rmdir",
            "_wrmdir",
            "system",
            "_wsystem",
            "popen",
            "_popen",
            "_wpopen",
            "execl",
            "execle",
            "execlp",
            "execv",
            "execve",
            "execvp",
            "execvpe",
            "_execv",
            "_execve",
            "fork",
            "vfork",
        }
    )

    def _c_coerce_path_str(arg: Any) -> str | None:
        if _isinstance(arg, (_str, _bytes, _bytearray, _PathLike)):
            try:
                return _fsdecode(arg)
            except (TypeError, ValueError):
                return None
        return None

    def _c_resolve_str(raw_s: str, base_cwd: str | None = None) -> str:
        norm_s = _c_to_posix(raw_s)
        if _isabs(raw_s) or _isabs(norm_s):
            full = norm_s
        else:
            cwd_use = base_cwd if base_cwd is not None else _getcwd()
            full = _join(cwd_use, raw_s)
        try:
            return _c_to_posix(_realpath(full))
        except OSError:
            return _c_to_posix(_abspath(full))

    def _c_rel_posix(resolved_s: str) -> str | None:
        p_pos = _c_to_posix(resolved_s).rstrip("/")
        p_n = _c_norm_key(p_pos)
        if p_n == _root_real_n:
            return ""
        prefix = _root_real_n + "/"
        if p_n.startswith(prefix):
            return p_pos[_len(_root_real) + 1 :]
        return None

    def _c_in_zones(resolved_s: str, zones: tuple[str, ...], include_ancestors: bool = False) -> bool:
        rel = _c_rel_posix(resolved_s)
        if rel is None:
            return False
        rel_n = _c_norm_key(rel)
        for z in zones:
            if rel_n == z or rel_n.startswith(z + "/"):
                return True
            if include_ancestors and (rel_n == "" or rel_n == "." or z.startswith(rel_n + "/")):
                return True
        return False

    def _c_is_write_mode(mode: Any, flags: Any = None) -> bool:
        if _isinstance(mode, _str):
            return _any(ch in mode for ch in ("w", "a", "x", "+"))
        if _isinstance(flags, _int):
            return bool(flags & _write_bits)
        return False

    def _c_check_protected_target(raw_s: str, event: str, include_ancestors: bool = False) -> None:
        resolved = _c_resolve_str(raw_s)
        if _c_in_zones(resolved, _data_zones, include_ancestors=include_ancestors):
            raise _exc_cls(
                f"[RW-GUARD] Read-only script `{active_script}` attempted `{event}` on protected data zone: {resolved}"
            )
        if _c_in_zones(resolved, _code_zones, include_ancestors=include_ancestors):
            raise _exc_cls(
                f"[RW-GUARD] Read-only script `{active_script}` attempted `{event}` on protected code zone: {resolved}"
            )
        rel = _c_rel_posix(resolved)
        if rel is not None:
            bname = _basename(resolved)
            # Block Windows NTFS Alternate Data Streams (`evil.json:stream`) inside repo unconditionally!
            if _is_nt and ":" in bname:
                raise _exc_cls(
                    f"[RW-GUARD] Read-only script `{active_script}` forbidden from `{event}` on NTFS alternate data stream `{bname}`"
                )
            # Defeat Windows trailing-dot/space extension spoofing (`evil.json.` -> `evil.json`)
            clean_name = bname.split(":", 1)[0].rstrip(". ") if _is_nt else bname
            suffix = _splitext(clean_name)[1].lower()
            if suffix in _protected_exts:
                is_diag_report = _is_diag_script and suffix == ".json"
                if not clean_name.lower().endswith(".alignment.json") and not is_diag_report:
                    raise _exc_cls(
                        f"[RW-GUARD] Read-only script `{active_script}` forbidden from `{event}` on protected data file `{bname}`"
                    )

    def _c_env_is_safe(env_map: Any) -> bool:
        for k, v in env_map.items():
            ku = _str(k).upper()
            vs = _str(v) if v is not None else ""
            if ku in _strict_forbidden_env and vs != "":
                return False
            if ku in _frozen_user_env_keys and vs != _frozen_user_env.get(ku, ""):
                return False
            if ku == "PYTHONPATH" and vs != "":
                for entry in vs.split(_pathsep):
                    entry_s = entry.strip()
                    if not entry_s:
                        continue
                    ent_real_n = _c_norm_key(_c_to_posix(_realpath(entry_s)).rstrip("/"))
                    if ent_real_n not in _frozen_pythonpath_entries:
                        return False
        return True

    def _c_is_allowed_fig_script(script_raw: str, base_cwd: str | None = None) -> bool:
        if script_raw.startswith("-"):
            return False
        resolved = _c_resolve_str(script_raw, base_cwd=base_cwd)
        rel = _c_rel_posix(resolved)
        if rel is None:
            return False
        rel_n = _c_norm_key(rel)
        return rel_n.startswith("scripts/figures/generate_fig") and rel_n.endswith(".py")

    def _c_is_allowed_figure_subprocess(popen_args: tuple[Any, ...]) -> bool:
        if not _allow_fig_subproc or not popen_args:
            return False
        # 1. Validate explicit `executable` (popen_args[0]) if provided!
        explicit_exe = popen_args[0] if _len(popen_args) >= 1 else None
        if explicit_exe is not None:
            exe0_s = _c_coerce_path_str(explicit_exe)
            if exe0_s is None:
                return False
            if _c_norm_key(_c_to_posix(_realpath(exe0_s))) != _sys_exe_real_n:
                return False

        # 2. Validate argv[0] == frozen sys.executable
        argv = popen_args[1] if _len(popen_args) >= 2 else None
        if not _isinstance(argv, (_list, _tuple)) or _len(argv) < 2:
            return False
        exe_s = _c_coerce_path_str(argv[0])
        if exe_s is None:
            return False
        if _c_norm_key(_c_to_posix(_realpath(exe_s))) != _sys_exe_real_n:
            return False

        # 3. Validate cwd (resolve argv[1] relative to child cwd, NEVER parent cwd!)
        cwd_arg = popen_args[2] if _len(popen_args) >= 3 else None
        child_cwd: str | None = None
        if cwd_arg is not None:
            cwd_s = _c_coerce_path_str(cwd_arg)
            if cwd_s is None:
                return False
            child_cwd = _c_resolve_str(cwd_s)

        # 4. Validate env (BOTH explicit dict AND inherited os.environ when env is None!)
        env_arg = popen_args[3] if _len(popen_args) >= 4 else None
        if env_arg is None:
            if not _c_env_is_safe(_environ):
                return False
        elif _isinstance(env_arg, _dict):
            if not _c_env_is_safe(env_arg):
                return False
        else:
            return False

        # 5. Must invoke a `scripts/figures/generate_fig*.py` script (never -c/-m/arbitrary scripts)
        script_s = _c_coerce_path_str(argv[1])
        if script_s is None:
            return False
        return _c_is_allowed_fig_script(script_s, base_cwd=child_cwd)

    def _c_is_allowed_winapi_create_process(cp_args: tuple[Any, ...], explicit_env: Any = None) -> bool:
        if not _allow_fig_subproc or _len(cp_args) < 2:
            return False
        app_name, cmd_line = cp_args[0], cp_args[1]
        child_cwd_arg = cp_args[2] if _len(cp_args) >= 3 else None
        child_cwd: str | None = None
        if child_cwd_arg is not None:
            cs = _c_coerce_path_str(child_cwd_arg)
            if cs is not None:
                child_cwd = _c_resolve_str(cs)
        if explicit_env is not None:
            if not _isinstance(explicit_env, _dict) or not _c_env_is_safe(explicit_env):
                return False
        elif not _c_env_is_safe(_environ):
            return False
        if app_name is not None:
            as_s = _c_coerce_path_str(app_name)
            if as_s is None or _c_norm_key(_c_to_posix(_realpath(as_s))) != _sys_exe_real_n:
                return False
        if not _isinstance(cmd_line, _str) or not cmd_line.strip():
            return False
        try:
            tokens = _shlex_split(cmd_line, posix=False)
        except ValueError:
            return False
        if _len(tokens) < 2:
            return False
        tok0 = tokens[0].strip('"')
        tok1 = tokens[1].strip('"')
        if _c_norm_key(_c_to_posix(_realpath(tok0))) != _sys_exe_real_n:
            return False
        return _c_is_allowed_fig_script(tok1, base_cwd=child_cwd)

    def _c_check_win_createfile(file_name: Any, desired_access: Any, extra_args: Any = (), kw: Any = None) -> None:
        raw_s = _c_coerce_path_str(file_name)
        if raw_s is None:
            return
        # Block any write/modify/delete/attribute/create access:
        # GENERIC_WRITE(0x40000000), GENERIC_ALL(0x10000000), MAXIMUM_ALLOWED(0x02000000),
        # FILE_WRITE_DATA(0x2), FILE_APPEND_DATA(0x4), FILE_WRITE_EA(0x10),
        # FILE_WRITE_ATTRIBUTES(0x100), DELETE(0x10000), WRITE_DAC(0x40000), WRITE_OWNER(0x80000)
        # or creating/overwriting disposition (CREATE_NEW=1, CREATE_ALWAYS=2, OPEN_ALWAYS=4, TRUNCATE_EXISTING=5).
        write_access_mask = (
            0x40000000
            | 0x10000000
            | 0x02000000
            | 0x00000002
            | 0x00000004
            | 0x00000010
            | 0x00000100
            | 0x00010000
            | 0x00040000
            | 0x00080000
        )
        eff_access = desired_access
        if eff_access is None and _isinstance(kw, _dict):
            eff_access = kw.get("desired_access")
        is_write = not _isinstance(eff_access, _int) or bool(eff_access & write_access_mask)
        disp = extra_args[2] if _len(extra_args) >= 3 else (kw.get("creation_disposition") if _isinstance(kw, _dict) else None)
        if not is_write and _isinstance(disp, _int) and disp in (1, 2, 4, 5):
            is_write = True
        if is_write:
            _c_check_protected_target(raw_s, "_winapi.CreateFile", include_ancestors=False)

    def _c_check_win_createprocess_call(a: tuple[Any, ...], kw: dict[str, Any]) -> None:
        app_name = a[0] if _len(a) >= 1 else kw.get("application_name")
        cmd_line = a[1] if _len(a) >= 2 else kw.get("command_line")
        env_map = a[6] if _len(a) >= 7 else kw.get("env_mapping")
        cur_dir = a[7] if _len(a) >= 8 else kw.get("current_directory")
        if not _c_is_allowed_winapi_create_process((app_name, cmd_line, cur_dir), explicit_env=env_map):
            raise _exc_cls(
                f"[RW-GUARD] Read-only script `{active_script}` forbidden from `_winapi.CreateProcess` with unauthorized args/env"
            )

    def _c_check_sqlite_connect(db_arg: Any) -> None:
        raw_s = _c_coerce_path_str(db_arg)
        if raw_s is None:
            return
        if raw_s == ":memory:" or raw_s == "":
            return
        check_path = raw_s
        if raw_s.lower().startswith("file:"):
            uri_body = raw_s[5:]
            path_part, _, query_part = uri_body.partition("?")
            q_tokens = [tok.strip().lower() for tok in query_part.split("&") if tok.strip()]
            if "mode=ro" in q_tokens and not _any(t.startswith("mode=") and t != "mode=ro" for t in q_tokens):
                return
            # Percent-decode URI (%64ata -> data) AND strip RFC-8089 `file:///C:/` or `file://localhost/C:/`!
            decoded = _unquote_fn(path_part)
            if decoded.lower().startswith("//localhost/"):
                decoded = decoded[11:]
            elif decoded.startswith("///"):
                decoded = decoded[2:]
            if _is_nt and _len(decoded) >= 3 and decoded[0] == "/" and decoded[2] == ":":
                decoded = decoded[1:]
            check_path = decoded
        if check_path and check_path != ":memory:":
            _c_check_protected_target(check_path, "sqlite3.connect", include_ancestors=False)

    def _c_check_ctypes_dlsym(sym_arg: Any) -> None:
        # Block integer ordinal lookups (e.g., kernel32[1]) unconditionally!
        if _isinstance(sym_arg, _int):
            raise _exc_cls(
                f"[RW-GUARD] Read-only script `{active_script}` forbidden from resolving DLL export by integer ordinal via `ctypes.dlsym`: {sym_arg}"
            )
        sym_s = _c_coerce_path_str(sym_arg)
        if sym_s is None:
            raise _exc_cls(
                f"[RW-GUARD] Read-only script `{active_script}` forbidden from non-string `ctypes.dlsym` lookup"
            )
        sl = sym_s.lower()
        if sl in _dangerous_dlsym_exact or _any(sl.startswith(pref) for pref in _dangerous_dlsym_prefixes):
            raise _exc_cls(
                f"[RW-GUARD] Read-only script `{active_script}` forbidden from resolving OS I/O or exec symbol via `ctypes.dlsym`: {sym_s}"
            )

    def _c_open_checker(path: Any, flags: int, dir_fd: int | None) -> None:
        if _c_is_write_mode(None, flags):
            if dir_fd is not None:
                raise _exc_cls(
                    f"[RW-GUARD] Read-only script `{active_script}` forbidden from `os.open` write with dir_fd"
                )
            raw_s = _c_coerce_path_str(path)
            if raw_s is not None:
                _c_check_protected_target(raw_s, "os.open", include_ancestors=False)

    def _c_copyfile_checker(dst: Any, event: str) -> None:
        raw_s = _c_coerce_path_str(dst)
        if raw_s is not None:
            _c_check_protected_target(raw_s, event, include_ancestors=True)

    _mutating_os_events = frozenset(
        {
            "os.remove",
            "os.unlink",
            "os.rename",
            "os.replace",
            "os.chmod",
            "os.chown",
            "os.chflags",
            "os.lchflags",
            "os.link",
            "os.symlink",
            "os.truncate",
            "os.mkdir",
            "os.rmdir",
            "os.utime",
        }
    )
    _fd_mutating_events = frozenset({"os.chmod", "os.truncate", "os.chown", "os.utime"})
    _unconditional_blocked_events = frozenset(
        {
            "os.fchdir",
            "os.system",
            "os.posix_spawn",
            "os.startfile",
            "os.exec",
            "os.spawn",
            "os.fork",
            "os.forkpty",
            "winreg.SetValue",
            "winreg.CreateKey",
            "winreg.DeleteKey",
            "winreg.DeleteValue",
        }
    )

    def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "open":
            if _len(args) < 3:
                return
            file_arg, mode_arg, flags_arg = args[0], args[1], args[2]
            raw_s = _c_coerce_path_str(file_arg)
            if raw_s is None or not _c_is_write_mode(mode_arg, flags_arg):
                return
            _c_check_protected_target(raw_s, "open", include_ancestors=False)
        elif event in _mutating_os_events:
            # Block raw integer file descriptor mutations (chmod/truncate/chown/utime on fd)
            if event in _fd_mutating_events and _len(args) >= 1 and _isinstance(args[0], _int):
                raise _exc_cls(
                    f"[RW-GUARD] Read-only script `{active_script}` forbidden from `{event}` on raw file descriptor"
                )
            # Reject any real custom dir_fd (fd >= 0); CPython 3.13 emits AT_FDCWD (-100) for normal calls
            if event in ("os.remove", "os.unlink", "os.chmod", "os.chown", "os.mkdir", "os.rmdir", "os.utime"):
                if _len(args) >= 2 and _isinstance(args[-1], _int) and args[-1] >= 0:
                    raise _exc_cls(
                        f"[RW-GUARD] Read-only script `{active_script}` forbidden from `{event}` with dir_fd"
                    )
            if event in ("os.rename", "os.replace", "os.link", "os.symlink") and _len(args) >= 4:
                if _any(_isinstance(fd, _int) and fd >= 0 for fd in args[2:4]):
                    raise _exc_cls(
                        f"[RW-GUARD] Read-only script `{active_script}` forbidden from `{event}` with dir_fd"
                    )
            for p_arg in args:
                raw_s = _c_coerce_path_str(p_arg)
                if raw_s is not None:
                    _c_check_protected_target(raw_s, event, include_ancestors=True)
        elif event in ("shutil.copyfile", "shutil.copytree", "shutil.copymode", "shutil.copystat", "_winapi.CopyFile2"):
            if _len(args) >= 2:
                dst_s = _c_coerce_path_str(args[1])
                if dst_s is not None:
                    _c_check_protected_target(dst_s, event, include_ancestors=True)
        elif event == "_winapi.CreateJunction":
            for p_arg in args:
                tgt_s = _c_coerce_path_str(p_arg)
                if tgt_s is not None:
                    _c_check_protected_target(tgt_s, event, include_ancestors=True)
        elif event in ("shutil.rmtree", "shutil.chown", "shutil.make_archive"):
            if _len(args) >= 1:
                tgt_s = _c_coerce_path_str(args[0])
                if tgt_s is not None:
                    _c_check_protected_target(tgt_s, event, include_ancestors=True)
        elif event == "shutil.unpack_archive":
            extract_arg = args[1] if _len(args) >= 2 else None
            tgt_s = _c_coerce_path_str(extract_arg) if extract_arg is not None else _getcwd()
            if tgt_s is not None:
                _c_check_protected_target(tgt_s, event, include_ancestors=True)
        elif event == "os.chdir":
            raw_s = _c_coerce_path_str(args[0]) if args else None
            if raw_s is not None:
                resolved = _c_resolve_str(raw_s)
                if _c_in_zones(resolved, _data_zones, include_ancestors=False) or _c_in_zones(
                    resolved, _code_zones, include_ancestors=False
                ):
                    raise _exc_cls(
                        f"[RW-GUARD] Read-only script `{active_script}` forbidden from `os.chdir` into protected zone: {resolved}"
                    )
        elif event in ("os.putenv", "os.unsetenv"):
            if args:
                key_s = _c_coerce_path_str(args[0])
                if key_s is not None and key_s.upper() in _all_guarded_env:
                    raise _exc_cls(
                        f"[RW-GUARD] Read-only script `{active_script}` forbidden from mutating env var `{key_s}`"
                    )
        elif event in _unconditional_blocked_events:
            raise _exc_cls(
                f"[RW-GUARD] Read-only script `{active_script}` forbidden from `{event}`"
            )
        elif event == "subprocess.Popen":
            if not _c_is_allowed_figure_subprocess(args):
                raise _exc_cls(
                    f"[RW-GUARD] Read-only script `{active_script}` forbidden from spawning unauthorized subprocess: {args[:2]}"
                )
        elif event == "_winapi.CreateProcess":
            if not _c_is_allowed_winapi_create_process(args):
                raise _exc_cls(
                    f"[RW-GUARD] Read-only script `{active_script}` forbidden from raw `_winapi.CreateProcess`: {args[:2]}"
                )
        elif event == "sqlite3.connect":
            # Read-only plotting/diagnostic scripts never require SQLite; blocking unconditionally
            # closes sqlite3.Connection(":memory:") + ATTACH DATABASE and unbound set_authorizer escapes!
            raise _exc_cls(
                f"[RW-GUARD] Read-only script `{active_script}` forbidden from `sqlite3.connect` ({args[:1]})"
            )
        elif event == "ctypes.dlsym":
            if _len(args) >= 2:
                _c_check_ctypes_dlsym(args[1])
        elif event == "_winapi.CreateFile":
            if args:
                _c_check_win_createfile(args[0], args[1] if _len(args) >= 2 else None, args[2:])

    hook_key = (_c_norm_key(_str(active_root_path)), _c_norm_key(active_script), _allow_fig_subproc)
    if not _REGISTER_GUARD(
        hook_key,
        _c_open_checker,
        _c_copyfile_checker,
        _c_check_win_createfile,
        _c_check_win_createprocess_call,
    ):
        return
    sys.addaudithook(_audit_hook)


_MANIFEST_LOCK = threading.RLock()
_AUTH_CODE_CACHE: dict[tuple[str, int, int], frozenset[bytes]] = {}


def _authentic_code_objects(file_path: Path) -> frozenset[bytes]:
    """Return the set of authentic CPython `co_code` byte strings compiled from `file_path` on disk."""
    st = file_path.stat()
    key = (str(file_path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    cached = _AUTH_CODE_CACHE.get(key)
    if cached is not None:
        return cached
    src = file_path.read_text(encoding="utf-8")
    root_code = compile(src, str(file_path), "exec")
    codes: set[bytes] = set()
    stack = [root_code]
    while stack:
        co = stack.pop()
        codes.add(co.co_code)
        for c in co.co_consts:
            if hasattr(c, "co_code") and hasattr(c, "co_consts"):
                stack.append(c)
    res = frozenset(codes)
    _AUTH_CODE_CACHE[key] = res
    return res


class VerifiedDataStore:
    """Single-source-of-truth read/write gateway for Flow4Spin datasets and figure data."""

    def __init__(self, repo_root: str | Path | None = None) -> None:
        self.repo_root = Path(repo_root).resolve() if repo_root else _default_repo_root()
        self.policy = _load_policy()
        self.manifest_path = self.repo_root / "provenance/DATA_PROVENANCE_MANIFEST.json"

    def _find_manifest_entry(self, entries: dict[str, Any], rel: str) -> tuple[str | None, dict[str, Any] | None]:
        if rel in entries:
            return rel, entries[rel]
        if _CASE_INSENSITIVE_FS:
            rel_n = _norm_key(rel)
            for k, v in entries.items():
                if _norm_key(k) == rel_n:
                    return k, v
        return None, None

    def _assert_whitelisted(self, producer: str | Path) -> str:
        if not verify_caller_write_permission(producer, repo_root=self.repo_root):
            raise ProvenanceWriteViolationError(
                f"[RW-GUARD] Caller `{producer}` is NOT on the Flow4Spin write whitelist!"
            )
        rel = _rel_posix(Path(producer), self.repo_root)
        assert rel is not None
        rel_norm = _norm_key(rel)

        # Verify:
        #   1) NO read-only consumer script is anywhere on the active Python call stack;
        #   2) The claimed `producer` file itself is genuinely bound to an active frame on
        #      the Python call stack (matching co_filename, f_globals['__file__'], AND a
        #      genuine loaded sys.modules entry — blocking spoofed strings, detached threads,
        #      and compile()/exec() synthetic filename forgery!).
        producer_on_stack = False
        for frame_info in inspect.stack():
            f_rel = _rel_posix(Path(frame_info.filename), self.repo_root)
            if f_rel is None:
                continue
            for ro in self.policy.get("readonly_consumers", []):
                if _matches_policy_rule(f_rel, ro):
                    raise ProvenanceWriteViolationError(
                        f"[RW-GUARD] Read-only consumer `{f_rel}` detected on call stack during data write!"
                    )
            if _norm_key(f_rel) == rel_norm:
                fg = frame_info.frame.f_globals
                g_file = fg.get("__file__")
                g_name = fg.get("__name__")
                if not isinstance(g_file, str) or not isinstance(g_name, str):
                    continue
                g_rel = _rel_posix(Path(g_file), self.repo_root)
                if g_rel is None or _norm_key(g_rel) != rel_norm:
                    continue
                mod = sys.modules.get(g_name)
                mod_file = getattr(mod, "__file__", None) if mod is not None else None
                if not isinstance(mod_file, str):
                    continue
                # Verify authentic module frame binding (`mod.__dict__ is fg` AND authentic
                # SourceFileLoader ModuleSpec origin matching `rel`, or authentic `__main__`
                # script matching `sys.argv[0]`), blocking synthetic `types.ModuleType` + dummy `__spec__`!
                if getattr(mod, "__dict__", None) is not fg:
                    continue
                if g_name == "__main__":
                    argv0 = sys.argv[0] if sys.argv else ""
                    if not argv0 or argv0 in ("-c", "-m", "<stdin>"):
                        continue
                    a_rel = _rel_posix(Path(argv0), self.repo_root)
                    if a_rel is None or _norm_key(a_rel) != rel_norm:
                        continue
                else:
                    spec = getattr(mod, "__spec__", None)
                    if not isinstance(spec, importlib.machinery.ModuleSpec):
                        continue
                    if not isinstance(spec.loader, importlib.machinery.SourceFileLoader):
                        continue
                    origin = getattr(spec, "origin", None)
                    if not isinstance(origin, str):
                        continue
                    o_rel = _rel_posix(Path(origin), self.repo_root)
                    if o_rel is None or _norm_key(o_rel) != rel_norm:
                        continue
                m_rel = _rel_posix(Path(mod_file), self.repo_root)
                if m_rel is not None and _norm_key(m_rel) == rel_norm:
                    # Final cryptographic bytecode check: `frame.f_code.co_code` MUST belong to
                    # the authentic source file on disk (defeats synthetic ModuleSpec/SourceFileLoader + exec!).
                    disk_path = (self.repo_root / rel).resolve()
                    try:
                        if frame_info.frame.f_code.co_code in _authentic_code_objects(disk_path):
                            producer_on_stack = True
                    except (OSError, SyntaxError):
                        pass

        if not producer_on_stack:
            raise ProvenanceWriteViolationError(
                f"[RW-GUARD] Claimed producer `{rel}` is not bound to a genuine module frame on the active Python call stack (spoofing, exec/compile forgery, or detached thread blocked)!"
            )
        return rel

    def _resolve_writable_data_target(self, rel_path: str | Path) -> tuple[Path, str]:
        target = (self.repo_root / rel_path).resolve()
        rel = _rel_posix(target, self.repo_root)
        if rel is None:
            raise ProvenanceWriteViolationError(f"Target outside repository: {target}")
        if not _is_in_protected_zone(target, self.repo_root, self.policy):
            raise ProvenanceWriteViolationError(
                f"[RW-GUARD] VerifiedDataStore may only write inside protected_data_zones, not `{rel}`"
            )
        if _norm_key(rel) == _norm_key("provenance/DATA_PROVENANCE_MANIFEST.json"):
            raise ProvenanceWriteViolationError(
                "[RW-GUARD] Direct overwrite of DATA_PROVENANCE_MANIFEST.json is forbidden."
            )
        return target, rel

    def _load_manifest(self) -> dict[str, Any]:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {
            "schema_version": "1.2",
            "policy_source": "src/flow4spin/provenance/policy.json",
            "entries": {},
        }

    def _atomic_write_bytes(self, target: Path, writer_fn: Any) -> None:
        """Write to a unique sibling temp file, atomically replace `target` (Windows retry safe), and lock read-only."""
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            writer_fn(tmp)
            for attempt in range(5):
                try:
                    if target.exists():
                        _set_writable(target)
                    os.replace(tmp, target)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))
            _set_readonly(target)
        except BaseException:
            if tmp.exists():
                try:
                    _set_writable(tmp)
                    tmp.unlink()
                except OSError:
                    pass
            if target.exists():
                _set_readonly(target)
            raise

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        payload_text = json.dumps(manifest, indent=2, sort_keys=True)
        self._atomic_write_bytes(
            self.manifest_path,
            lambda tmp: tmp.write_text(payload_text, encoding="utf-8"),
        )

    def _record_entry(
        self,
        rel_path: str,
        target: Path,
        *,
        producer_rel: str,
        checkpoint_path: str | Path | None = None,
        metadata: dict[str, Any] | None = None,
        is_static_auxiliary: bool = False,
    ) -> dict[str, Any]:
        ckpt_sha = None
        if not is_static_auxiliary:
            if checkpoint_path is not None and Path(checkpoint_path).exists():
                ckpt_sha = _sha256_file(Path(checkpoint_path))
            elif (self.repo_root / "checkpoints/flow4spin_v4_seed42.pt").exists():
                ckpt_sha = _sha256_file(self.repo_root / "checkpoints/flow4spin_v4_seed42.pt")
            elif (self.repo_root / "checkpoints/flow4spin.pt").exists():
                ckpt_sha = _sha256_file(self.repo_root / "checkpoints/flow4spin.pt")

        meta_out = dict(metadata or {})
        if is_static_auxiliary:
            meta_out.setdefault("artifact_kind", "static_auxiliary_preexisting")

        entry = {
            "sha256": _sha256_file(target),
            "size_bytes": target.stat().st_size,
            "producer": producer_rel,
            "checkpoint_sha256": ckpt_sha,
            "artifact_kind": "static_auxiliary_preexisting" if is_static_auxiliary else "model_generated",
            "test_mode": test_mode_label(),
            "utc_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "readonly_locked": _is_readonly(target),
            "metadata": meta_out,
        }
        with _MANIFEST_LOCK:
            manifest = self._load_manifest()
            entries = manifest.setdefault("entries", {})
            existing_k, _ = self._find_manifest_entry(entries, rel_path)
            if existing_k is not None and existing_k != rel_path:
                entries.pop(existing_k, None)
            entries[rel_path] = entry
            self._save_manifest(manifest)
        return entry

    def write_json(
        self,
        rel_path: str | Path,
        payload: Any,
        *,
        producer: str | Path,
        checkpoint_path: str | Path | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        producer_rel = self._assert_whitelisted(producer)
        target, rel = self._resolve_writable_data_target(rel_path)
        text = json.dumps(payload, indent=2, ensure_ascii=False)
        self._atomic_write_bytes(target, lambda tmp: tmp.write_text(text, encoding="utf-8"))
        return self._record_entry(
            rel, target, producer_rel=producer_rel, checkpoint_path=checkpoint_path, metadata=metadata
        )

    def write_npz(
        self,
        rel_path: str | Path,
        arrays: dict[str, np.ndarray],
        *,
        producer: str | Path,
        checkpoint_path: str | Path | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        producer_rel = self._assert_whitelisted(producer)
        target, rel = self._resolve_writable_data_target(rel_path)

        def _save_npz(tmp: Path) -> None:
            with tmp.open("wb") as fh:
                np.savez_compressed(fh, **arrays)

        self._atomic_write_bytes(target, _save_npz)
        return self._record_entry(
            rel, target, producer_rel=producer_rel, checkpoint_path=checkpoint_path, metadata=metadata
        )

    def write_torch(
        self,
        rel_path: str | Path,
        obj: Any,
        *,
        producer: str | Path,
        checkpoint_path: str | Path | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically save a PyTorch `.pt` checkpoint or dataset, lock read-only, and register SHA256."""
        import torch

        producer_rel = self._assert_whitelisted(producer)
        target, rel = self._resolve_writable_data_target(rel_path)
        self._atomic_write_bytes(target, lambda tmp: torch.save(obj, tmp))
        eff_ckpt = checkpoint_path if checkpoint_path is not None else (
            target if _norm_key(rel).startswith("checkpoints/") and target.suffix.lower() == ".pt" else None
        )
        return self._record_entry(
            rel, target, producer_rel=producer_rel, checkpoint_path=eff_ckpt, metadata=metadata
        )

    def register_existing_artifact(
        self,
        rel_path: str | Path,
        *,
        producer: str | Path,
        checkpoint_path: str | Path | None = None,
        metadata: dict[str, Any] | None = None,
        is_static_auxiliary: bool = False,
    ) -> dict[str, Any]:
        """Lock an existing verified core artifact read-only and register its SHA256.

        When `is_static_auxiliary=True` (for pre-existing raw DFT inputs or separate
        historical ablation studies), records `checkpoint_sha256=None` instead of
        falsely stamping the active model checkpoint hash onto unrelated files.
        """
        producer_rel = self._assert_whitelisted(producer)
        target, rel = self._resolve_writable_data_target(rel_path)
        if not target.exists():
            raise FileNotFoundError(target)
        _set_readonly(target)
        return self._record_entry(
            rel,
            target,
            producer_rel=producer_rel,
            checkpoint_path=None if is_static_auxiliary else checkpoint_path,
            metadata=metadata,
            is_static_auxiliary=is_static_auxiliary,
        )

    def _verify_file(self, target: Path, *, verify_hash: bool | None) -> None:
        rel = _rel_posix(target, self.repo_root)
        must_verify = (self.manifest_path.exists() or is_test_mode()) if verify_hash is None else bool(verify_hash)
        if not must_verify and not is_test_mode():
            return
        if not self.manifest_path.exists():
            raise ProvenanceIntegrityError("DATA_PROVENANCE_MANIFEST.json does not exist.")
        manifest = self._load_manifest()
        _, entry = self._find_manifest_entry(manifest.get("entries", {}), rel or "")
        if entry is None:
            raise ProvenanceIntegrityError(
                f"Untracked data artifact `{rel}` missing from DATA_PROVENANCE_MANIFEST.json."
            )
        actual_sha = _sha256_file(target)
        if actual_sha != entry["sha256"]:
            raise ProvenanceIntegrityError(
                f"SHA256 mismatch for `{rel}`: disk={actual_sha[:16]}... vs manifest={entry['sha256'][:16]}..."
            )

    def verify_file_if_tracked(self, target_path: str | Path) -> bool:
        """If `target_path` is tracked in DATA_PROVENANCE_MANIFEST.json, verify its SHA256."""
        target = Path(target_path).resolve()
        rel = _rel_posix(target, self.repo_root)
        if rel is None or not self.manifest_path.exists():
            return False
        manifest = self._load_manifest()
        _, entry = self._find_manifest_entry(manifest.get("entries", {}), rel)
        if entry is None:
            return False
        actual_sha = _sha256_file(target)
        if actual_sha != entry["sha256"]:
            raise ProvenanceIntegrityError(
                f"SHA256 mismatch for `{rel}`: disk={actual_sha[:16]}... vs manifest={entry['sha256'][:16]}..."
            )
        return True

    def read_json(self, rel_path: str | Path, *, verify_hash: bool | None = None) -> Any:
        target = (self.repo_root / rel_path).resolve()
        self._verify_file(target, verify_hash=verify_hash)
        return json.loads(target.read_text(encoding="utf-8"))

    def read_npz(self, rel_path: str | Path, *, verify_hash: bool | None = None) -> dict[str, np.ndarray]:
        target = (self.repo_root / rel_path).resolve()
        self._verify_file(target, verify_hash=verify_hash)
        out: dict[str, np.ndarray] = {}
        with np.load(target) as data:
            for k in data.files:
                arr = np.array(data[k], copy=True)
                arr.flags.writeable = False
                out[k] = arr
        return out

    def verify_all_manifest_entries(self, *, strict_os_readonly: bool | None = None) -> dict[str, Any]:
        errors: list[str] = []
        unlocked_warnings: list[str] = []
        if strict_os_readonly is None:
            strict_os_readonly = os.environ.get("FLOW4SPIN_STRICT_OS_READONLY", "").strip().lower() in (
                "1",
                "true",
                "on",
                "yes",
            )
        if not self.manifest_path.exists():
            return {
                "ok": False,
                "checked": 0,
                "errors": ["DATA_PROVENANCE_MANIFEST.json missing"],
                "unlocked_warnings": [],
            }
        manifest = self._load_manifest()
        entries = manifest.get("entries", {})
        v4_ckpt = self.repo_root / "checkpoints/flow4spin_v4_seed42.pt"
        live_ckpt = v4_ckpt if v4_ckpt.exists() else (self.repo_root / "checkpoints/flow4spin.pt")
        live_ckpt_sha = _sha256_file(live_ckpt) if live_ckpt.exists() else None
        checked = 0
        for rel, entry in entries.items():
            checked += 1
            target = self.repo_root / rel
            if not target.exists():
                errors.append(f"Missing tracked file: {rel}")
                continue
            if not verify_caller_write_permission(self.repo_root / entry.get("producer", ""), repo_root=self.repo_root):
                errors.append(f"Unwhitelisted producer `{entry.get('producer')}` for `{rel}`")
            actual_sha = _sha256_file(target)
            if actual_sha != entry.get("sha256"):
                errors.append(
                    f"SHA256 tampered for `{rel}`: disk={actual_sha[:12]} vs manifest={str(entry.get('sha256'))[:12]}"
                )
            if not _is_readonly(target):
                if strict_os_readonly:
                    errors.append(f"Protected data file `{rel}` is NOT OS read-only locked.")
                else:
                    unlocked_warnings.append(rel)
            if live_ckpt_sha is not None and _norm_key(rel).startswith("data/figure_data/"):
                art_kind = entry.get("artifact_kind", "model_generated")
                if art_kind == "model_generated":
                    if entry.get("checkpoint_sha256") != live_ckpt_sha:
                        errors.append(
                            f"Missing/stale checkpoint_sha256 for model_generated `{rel}`: manifest={str(entry.get('checkpoint_sha256'))[:12]} vs live={live_ckpt_sha[:12]}"
                        )
                elif entry.get("checkpoint_sha256") is not None:
                    errors.append(
                        f"Static auxiliary `{rel}` must have checkpoint_sha256=None, found {str(entry.get('checkpoint_sha256'))[:12]}"
                    )

        # Audit ALL manifest-audited zones across ALL protected data extensions (case-normalized)
        protected_exts = {ext.lower() for ext in self.policy.get("protected_data_extensions", [])}
        audited_zones = self.policy.get("manifest_audited_zones", ["data/figure_data", "data/datasets", "checkpoints"])
        for zone in audited_zones:
            zd = self.repo_root / zone
            if not zd.exists():
                continue
            for f in sorted(zd.rglob("*")):
                if f.is_file() and f.suffix.lower() in protected_exts:
                    rel = _rel_posix(f, self.repo_root)
                    if rel is not None and self._find_manifest_entry(entries, rel)[1] is None:
                        errors.append(f"Untracked data file in {zone}: {rel}")

        return {
            "ok": len(errors) == 0,
            "checked": checked,
            "errors": errors,
            "unlocked_warnings": unlocked_warnings,
        }
