"""Small shared helpers for safe local file publication and process locking."""

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def process_lock(path: Path):
    """Prevent CLI/server processes refreshing together using an OS file lock."""
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            acquire = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            acquire = lambda: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(handle, fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as error:
            import errno
            if error.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise
            yield False
            return
        try:
            yield True
        finally:
            handle.seek(0)
            release()



def write_json_atomic(path: Path, payload) -> None:
    """Write fully before replacing; a failed write leaves the old file intact."""
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp") as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            import os
            os.fsync(handle.fileno())
        temporary.replace(path)
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not save '{path}': {error}") from error
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()

