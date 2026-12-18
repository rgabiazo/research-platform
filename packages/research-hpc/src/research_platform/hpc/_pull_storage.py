"""Native no-replace directory publication and conservative refusal handling for pulls."""

import os
from pathlib import Path
import sys


class PullBackendUnavailable(ValueError):
    """The native operation could not be invoked."""


def publish_pull(source: Path, destination: Path, identity: tuple[int, int]) -> None:
    """Fail closed when the host cannot rename a directory without replacing another."""
    import ctypes

    if sys.platform.startswith("linux"):
        symbol, flag = "renameat2", 1  # RENAME_NOREPLACE
    elif sys.platform == "darwin":
        symbol, flag = "renameatx_np", 4  # RENAME_EXCL
    else:
        raise PullBackendUnavailable("Pull requires native no-replace rename support on Linux or macOS.")
    try:
        rename = getattr(ctypes.CDLL(None, use_errno=True), symbol)
    except (OSError, AttributeError) as exc:
        raise PullBackendUnavailable("Pull requires native no-replace rename support.") from exc
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    parent = destination.parent
    fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if (info.st_dev, info.st_ino) != identity:
            raise ValueError("Pull destination parent changed.")
        if rename(fd, os.fsencode(source.relative_to(parent)), fd, os.fsencode(destination.name), flag):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), destination)
    finally:
        os.close(fd)


def _darwin_local(fd: int) -> bool:
    import ctypes

    # Darwin attrlist requests ATTR_VOL_INFO, ATTR_VOL_MOUNTFLAGS and ATTR_VOL_FSTYPENAME.
    get = ctypes.CDLL(None).fgetattrlist
    get.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong)
    get.restype = ctypes.c_int
    request = (ctypes.c_uint32 * 6)(5, 0, 0x80004000 | 0x00100000, 0, 0, 0)
    reply = (ctypes.c_uint32 * 32)()
    if get(fd, request, reply, ctypes.sizeof(reply), 0) != 0:
        return False
    size, flags, offset, length = reply[:4]
    # The attrreference offset is relative to its own position at byte 8.
    start = 8 + offset
    return (
        bool(flags & 0x1000)  # MNT_LOCAL
        and 16 <= start < start + length <= size <= ctypes.sizeof(reply)
        and bytes(reply)[start:start + length] in {b"apfs\0", b"hfs\0"}
    )


def _linux_local(fd: int) -> bool:
    # Match the pinned descriptor's mount. Stacked and unknown types stay uncertain.
    with open(f"/proc/self/fdinfo/{fd}", "rb") as info:
        mount = next(line.split()[1] for line in info if line.startswith(b"mnt_id:"))
    with open("/proc/self/mountinfo", "rb") as mounts:
        record = next(line for line in mounts if line.startswith(mount + b" "))
    kind = record.split(b" - ", 1)[1].split()[0]
    return kind in {b"ext2", b"ext3", b"ext4", b"xfs", b"btrfs", b"tmpfs", b"f2fs"}


def local_pull_storage(fd: int) -> bool:
    """Allow rollback after a rename error only on identifiable local storage."""
    try:
        if sys.platform == "darwin":
            return _darwin_local(fd)
        if sys.platform.startswith("linux"):
            return _linux_local(fd)
    except (AttributeError, OSError, StopIteration, IndexError):
        return False
    return False
