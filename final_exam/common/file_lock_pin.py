"""Process locks shared by pin search workers, reports and cache builders."""
from contextlib import contextmanager
import errno
import os
import time

if os.name == 'nt':
    import msvcrt
else:
    import fcntl


def _windows_lock(fd, blocking):
    # All handles open at offset zero. A lock can extend beyond EOF, so an
    # existing empty lock file needs no initialization or data writes.
    while True:
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            if not blocking:
                return False
            # LK_LOCK gives up after ten attempts. An import can take longer.
            time.sleep(0.1)


@contextmanager
def exclusive_lock_pin(path, *, blocking=True, mode=0o666):
    """Hold a persistent lock file. Nonblocking contenders receive False."""
    flags = os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags, mode)
    try:
        if os.name == 'nt':
            acquired = _windows_lock(fd, blocking)
        else:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
                acquired = True
            except BlockingIOError:
                if blocking:
                    raise
                acquired = False
        try:
            yield acquired
        finally:
            if acquired:
                if os.name == 'nt':
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
