"""Validate local rsync exclusion files and bind their ordered selection to argv."""

from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
import stat


def exclusion_path(value: str | Path) -> Path:
    if not isinstance(value, (str, Path)):
        raise ValueError("Expected a transfer exclusion file path.")
    if not str(value) or "\0" in str(value) or str(Path(value)) == "-":
        raise ValueError("Expected a nonempty transfer exclusion file path without NUL or stdin notation.")
    return Path(value)


def _identity(info: os.stat_result) -> list[int]:
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def read_exclusion(value: str | Path, *, optional: bool = False) -> dict | None:
    """Read a regular file without following links or opening a special file."""
    path = exclusion_path(value)
    absolute = path.absolute()
    found = False
    try:
        with ExitStack() as stack:
            directory = os.open(absolute.anchor, os.O_RDONLY | os.O_DIRECTORY)
            stack.callback(os.close, directory)
            parents = []
            for part in absolute.parts[1:-1]:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                stack.callback(os.close, child)
                parents.append((directory, part, child))
                directory = child
            info = os.stat(absolute.name, dir_fd=directory, follow_symlinks=False)
            found = True
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(f"Expected a single regular transfer exclusion file: {path}")
            fd = os.open(absolute.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(fd, "rb") as stream:
                opened = os.fstat(fd)
                if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or _identity(info) != _identity(opened):
                    raise ValueError(f"Transfer exclusion file changed while opening: {path}")
                digest = sha256()
                for chunk in iter(lambda: stream.read(65536), b""):
                    if b"\0" in chunk:
                        raise ValueError(f"NUL byte in transfer exclusion file: {path}")
                    digest.update(chunk)
                current = os.stat(absolute.name, dir_fd=directory, follow_symlinks=False)
                if current.st_nlink != 1 or _identity(info) != _identity(current) or any(
                    not os.path.samestat(os.stat(part, dir_fd=parent, follow_symlinks=False), os.fstat(child))
                    for parent, part, child in parents
                ):
                    raise ValueError(f"Transfer exclusion file changed while reading: {path}")
                return {"path": str(value), "sha256": digest.hexdigest(), "identity": _identity(info)}
    except FileNotFoundError as exc:
        if optional and not found:
            return None
        raise FileNotFoundError(f"Missing transfer exclusion file: {path}") from exc
    except OSError as exc:
        raise ValueError(f"Cannot read transfer exclusion file {path}: {exc.strerror}") from exc


def exclusion_values(paths: list[str | Path] | None) -> list[str | Path]:
    if paths is None:
        return []
    if not isinstance(paths, (list, tuple)):
        raise ValueError("Expected an ordered list of transfer exclusion files.")
    return list(paths)


def capture_exclusions(paths: list[str | Path]) -> list[dict]:
    records = []
    seen = set()
    for value in exclusion_values(paths):
        path = str(exclusion_path(value))
        if path not in seen:
            records.append(read_exclusion(path))
            seen.add(path)
    return records


def command_exclusions(command: list[str]) -> list[str]:
    """Read rsync's exclusion-file arguments, stopping before literal operands."""
    if not isinstance(command, list) or not all(isinstance(arg, str) for arg in command):
        raise ValueError("Invalid transfer command while checking exclusion files.")
    paths = []
    arguments = iter(command[1:])
    for arg in arguments:
        if arg == "--":
            break
        if arg == "-e":
            next(arguments, None)
            continue
        if arg == "--exclude-from":
            value = next(arguments, "")
        elif arg.startswith("--exclude-from="):
            value = arg.split("=", 1)[1]
        else:
            continue
        exclusion_path(value)
        paths.append(value)
    return paths


def verify_exclusions(command: list[str], records: list[dict]) -> list[dict]:
    if not isinstance(records, list) or any(not isinstance(item, dict) or "path" not in item for item in records):
        raise ValueError("Missing or invalid reviewed transfer exclusion files.")
    paths = [item["path"] for item in records]
    if command_exclusions(command) != paths:
        raise ValueError("Rendered transfer exclusion files differ from planning. Review the files and replan.")
    current = []
    for record in records:
        actual = read_exclusion(record["path"])
        if actual != record:
            raise ValueError(f"Transfer exclusion file changed since planning: {record['path']}")
        current.append(actual)
    return current
