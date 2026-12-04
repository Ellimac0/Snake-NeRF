# Copyright 2025 Camille Billouard, CNES.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reproducibility of the runs: parameter dumps, launch record and relaunch from a config.yml.

Every run writes in its folder:

* ``config.yml``: the full configuration (yaml dump of the TrainerConfig);
* ``params.json`` / ``params.txt``: every field of every configuration object, flattened
  (``pipeline.model.max_res = 2048``), to diff runs; parameters changed during the setup and
  resumptions are added under ``changed_during_setup`` and ``resumes``;
* ``run_command.txt``: command, working directory and the command that relaunches the run;
* ``code_version.txt``: library versions, git commit if any; ``code.diff``: uncommitted changes;
* ``code_snapshot.tar.gz``: the sources of the package (``--save-code-snapshot``).

Relaunch: ``ns-train <method> --load-config <run>/config.yml --run-name <new name> [overrides]``.

No function raises: a failure is printed and the run goes on.
"""

from __future__ import annotations

import dataclasses
import datetime
import enum
import hashlib
import io
import json
import math
import os
import platform
import shlex
import socket
import subprocess
import sys
import tarfile
from pathlib import Path, PurePath
from typing import Any, Dict, List, Optional, Tuple

import yaml

PARAMS_JSON = "params.json"
PARAMS_TXT = "params.txt"
_RUN_ONLY_FIELDS = ("run_name", "save_code_snapshot")
_SNAPSHOT_SUFFIXES = (".py", ".cu", ".cuh", ".cpp", ".h", ".hpp", ".yaml", ".yml", ".json", ".toml")
_NOT_SCALAR = object()


# --------------------------------------------------------------------------- parameters


def _qualname(obj: Any) -> str:
    """Dotted name of a class or function."""
    module = getattr(obj, "__module__", None) or ""
    name = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None) or repr(obj)
    return f"{module}.{name}" if module and module != "builtins" else str(name)


def _scalar(value: Any) -> Any:
    """JSON value of a leaf, or _NOT_SCALAR."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, enum.Enum):
        return _scalar(value.value)
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, type) or (callable(value) and not dataclasses.is_dataclass(value)):
        return _qualname(value)
    if hasattr(value, "item") and getattr(value, "ndim", 1) == 0:
        return _scalar(value.item())
    return _NOT_SCALAR


def flatten(obj: Any, prefix: str = "", out: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Walks a configuration object and returns ``{dotted.key: JSON value}``."""
    out = {} if out is None else out
    leaf = _scalar(obj)
    if leaf is not _NOT_SCALAR:
        out[prefix] = leaf
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        out[f"{prefix}.__class__" if prefix else "__class__"] = _qualname(type(obj))
        for f in dataclasses.fields(obj):
            flatten(getattr(obj, f.name, None), f"{prefix}.{f.name}" if prefix else f.name, out)
    elif isinstance(obj, dict):
        if not obj:
            out[prefix] = {}
        for key, value in obj.items():
            flatten(value, f"{prefix}.{key}" if prefix else str(key), out)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        values = list(obj)
        if all(_scalar(v) is not _NOT_SCALAR for v in values):
            out[prefix] = [_scalar(v) for v in values]
        else:
            for i, value in enumerate(values):
                flatten(value, f"{prefix}[{i}]", out)
    else:
        out[prefix] = repr(obj)
    return out


def _atomic_json(path: Path, data: Dict[str, Any]) -> None:
    """Writes a JSON file through a temporary file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf8")
    os.replace(tmp, path)


def write_params(config: Any, base_dir: Path, stage: str = "launch") -> None:
    """Writes params.json and params.txt.

    stage="launch" (ns-train, right after config.yml): new files. stage="setup" (Trainer.setup):
    the parameters changed during the setup of the same launch are recorded under
    ``changed_during_setup``; for a resumed run (another launch) the differences are appended
    under ``resumes`` and the original parameters are kept.
    """
    try:
        base_dir = Path(base_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
        params = flatten(config)
        path = base_dir / PARAMS_JSON
        now = datetime.datetime.now().isoformat(timespec="seconds")
        timestamp = getattr(config, "timestamp", None)
        previous = json.loads(path.read_text(encoding="utf8")) if stage != "launch" and path.is_file() else None
        if previous is None:
            _atomic_json(
                path,
                {
                    "written_at": now,
                    "stage": stage,
                    "method_name": getattr(config, "method_name", None),
                    "run_name": getattr(config, "run_name", None),
                    "timestamp": timestamp,
                    "n_params": len(params),
                    "params": params,
                },
            )
            lines = [f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in sorted(params.items())]
            (base_dir / PARAMS_TXT).write_text("\n".join(lines) + "\n", encoding="utf8")
            return
        before = previous.get("params", {})
        changed = {
            k: {"before": before.get(k, "<absent>"), "after": params.get(k, "<absent>")}
            for k in sorted(set(before) | set(params))
            if before.get(k, "<absent>") != params.get(k, "<absent>")
        }
        if previous.get("timestamp") == timestamp:
            previous["changed_during_setup"] = changed
        else:
            previous.setdefault("resumes", []).append({"timestamp": timestamp, "written_at": now, "changes": changed})
        _atomic_json(path, previous)
    except Exception as exc:  # noqa: BLE001  the record must not stop the run
        print(f"[run_record] params.json not written: {exc!r}")


# --------------------------------------------------------------------------- relaunch


def _fill_missing_fields(obj: Any, path: str, missing: List[str], seen: set) -> None:
    """Adds to the dataclasses loaded from a YAML the fields added to the code after it was written.

    yaml.Loader re-creates the objects without calling __init__, so such a field does not exist in
    the instance: its current default value is set and the field is reported.
    """
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            if f.name not in obj.__dict__:
                if f.default is not dataclasses.MISSING:
                    value = f.default
                elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
                    value = f.default_factory()  # type: ignore[misc]
                else:
                    continue
                object.__setattr__(obj, f.name, value)
                missing.append(f"{path}.{f.name}" if path else f.name)
            _fill_missing_fields(getattr(obj, f.name), f"{path}.{f.name}" if path else f.name, missing, seen)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _fill_missing_fields(v, f"{path}[{k!r}]", missing, seen)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _fill_missing_fields(v, f"{path}[{i}]", missing, seen)


def load_run_config(path: Path) -> Tuple[Any, List[str]]:
    """Loads the config.yml of a run. Returns (config, fields absent from the YAML)."""
    config = yaml.load(Path(path).read_text(), Loader=yaml.Loader)
    missing: List[str] = []
    _fill_missing_fields(config, "", missing, set())
    return config, [m for m in missing if m not in _RUN_ONLY_FIELDS]


def prepare_relaunch(config: Any) -> List[str]:
    """Resets what belongs to the original run rather than to its configuration.

    Returns the reset fields, for the record."""
    reset = []
    config.timestamp = "{timestamp}"
    config.run_name = None
    # A relaunch starts from scratch; a resumption is asked explicitly with --load-dir.
    for name in ("load_dir", "load_step"):
        if getattr(config, name, None) is not None:
            reset.append(f"{name}={getattr(config, name)}")
            setattr(config, name, None)
    return reset


def split_method_name(argv: List[str]) -> Tuple[Optional[str], List[str]]:
    """Separates the method name (first positional argument) from the rest of the command line."""
    if argv and not argv[0].startswith("-"):
        return argv[0], argv[1:]
    return None, list(argv)


def find_option(argv: List[str], *names: str) -> Optional[str]:
    """Value of a long option (--opt value or --opt=value), None if absent."""
    for i, token in enumerate(argv):
        for name in names:
            if token == name and i + 1 < len(argv):
                return argv[i + 1]
            if token.startswith(name + "="):
                return token.split("=", 1)[1]
    return None


# --------------------------------------------------------------------------- launch record


def _run(cmd: List[str], cwd: Path) -> Optional[str]:
    """Output of a command, None on failure."""
    try:
        out = subprocess.run(cmd, cwd=str(cwd), capture_output=True, check=False, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def _sha256(path: Path) -> str:
    """SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _module_info(name: str) -> str:
    """Version and location of a module."""
    try:
        module = __import__(name)
    except Exception as exc:  # noqa: BLE001  a missing dependency must not block the run
        return f"{name}: not importable ({exc.__class__.__name__})"
    return f"{name}: {getattr(module, '__version__', '?')} ({getattr(module, '__file__', '?')})"


def _snapshot(src_dir: Path, out_path: Path) -> str:
    """Archives the sources of src_dir (without __pycache__); returns a fingerprint of the content."""
    files = sorted(
        p for p in src_dir.rglob("*") if p.is_file() and p.suffix in _SNAPSHOT_SUFFIXES and "__pycache__" not in p.parts
    )
    content_hash = hashlib.sha256()
    with tarfile.open(out_path, "w:gz") as tar:
        for p in files:
            rel = p.relative_to(src_dir.parent)
            data = p.read_bytes()
            content_hash.update(str(rel).encode())
            content_hash.update(data)
            info = tarfile.TarInfo(str(rel))
            info.size = len(data)
            info.mtime = int(p.stat().st_mtime)
            tar.addfile(info, io.BytesIO(data))
    return f"{len(files)} files, content fingerprint {content_hash.hexdigest()}"


def write_run_record(
    config: Any,
    base_dir: Path,
    argv: List[str],
    source_config: Optional[Path],
    missing_fields: List[str],
    reset_fields: List[str],
    snapshot: bool = True,
    suffix: str = "",
) -> None:
    """Writes run_command.txt, code_version.txt, code.diff and code_snapshot.tar.gz in base_dir.

    ``suffix`` is appended to the file names (resumptions write next to the files of the first launch).
    """
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    cwd = Path.cwd()
    try:
        lines = [
            f"# {datetime.datetime.now().isoformat(timespec='seconds')} on {socket.gethostname()}",
            f"cd {shlex.quote(str(cwd))}",
            "ns-train " + shlex.join(argv),
            "",
            f"# source config: {source_config if source_config else 'none (method defaults)'}",
        ]
        if missing_fields:
            lines.append("# fields absent from the source YAML, current default value used:")
            lines += [f"#   {m}" for m in missing_fields]
        if reset_fields:
            lines.append("# reset for the relaunch: " + ", ".join(reset_fields))
        lines += [
            "",
            "# to run it again in a new folder:",
            f"ns-train {config.method_name} --load-config {shlex.quote(str(base_dir / 'config.yml'))} "
            "--run-name <new_name>",
            "",
        ]
        (base_dir / f"run_command{suffix}.txt").write_text("\n".join(lines), "utf8")
    except Exception as exc:  # noqa: BLE001
        print(f"[run_record] run_command.txt not written: {exc}")

    try:
        import nerfstudio

        pkg_dir = Path(nerfstudio.__file__).resolve().parent
        info = [
            f"python: {sys.version.split()[0]} ({sys.executable})",
            f"platform: {platform.platform()}",
            _module_info("torch"),
            _module_info("nerfacc"),
            _module_info("tinycudann"),
            _module_info("tyro"),
            f"nerfstudio: {pkg_dir}",
        ]
        for lock in ("pixi.lock", "pixi.toml", "pyproject.toml"):
            for root in (cwd, pkg_dir.parent):
                if (root / lock).is_file():
                    info.append(f"{lock}: {root / lock} sha256 {_sha256(root / lock)}")
                    break
        commit = _run(["git", "rev-parse", "HEAD"], pkg_dir)
        if commit:
            branch = (_run(["git", "rev-parse", "--abbrev-ref", "HEAD"], pkg_dir) or "?").strip()
            status = _run(["git", "status", "--porcelain"], pkg_dir) or ""
            info.append(f"git: {commit.strip()} (branch {branch}), {len(status.splitlines())} modified files")
            diff = _run(["git", "diff", "HEAD"], pkg_dir)
            if diff:
                (base_dir / f"code{suffix}.diff").write_text(diff, "utf8")
                info.append(f"uncommitted changes: code{suffix}.diff")
        else:
            info.append("git: no git repository around the package")
        if snapshot:
            info.append(
                f"code_snapshot{suffix}.tar.gz: " + _snapshot(pkg_dir, base_dir / f"code_snapshot{suffix}.tar.gz")
            )
        (base_dir / f"code_version{suffix}.txt").write_text("\n".join(info) + "\n", "utf8")
    except Exception as exc:  # noqa: BLE001
        print(f"[run_record] code_version.txt not written: {exc}")
