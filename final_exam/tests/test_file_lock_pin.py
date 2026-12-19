"""Verify worker contention and exercise the Windows retry path on Linux too."""
import errno
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from final_exam.common import file_lock_pin as locks


def test_lock_excludes_other_process_then_releases_on_exception(tmp_path):
    path = tmp_path / '模型.lock'
    child = """from final_exam.common.file_lock_pin import exclusive_lock_pin
import sys
with exclusive_lock_pin(sys.argv[1], blocking=False) as acquired:
    print(int(acquired))
"""

    def try_child():
        return subprocess.check_output(
            [sys.executable, '-c', child, str(path)], text=True,
            cwd=Path(__file__).resolve().parents[2], timeout=15).strip()

    with pytest.raises(RuntimeError, match='interrupted'):
        with locks.exclusive_lock_pin(path):
            assert try_child() == '0'
            raise RuntimeError('interrupted')
    assert try_child() == '1'
    assert path.read_bytes() == b''


def test_windows_lock_only_retries_contention(monkeypatch):
    busy = OSError(errno.EACCES, 'busy')
    attempt = Mock(side_effect=[busy, busy, None, OSError(errno.EIO, 'IO error')])
    sleep = Mock()
    monkeypatch.setattr(locks, 'msvcrt', SimpleNamespace(locking=attempt, LK_NBLCK=2),
                        raising=False)
    monkeypatch.setattr(locks, 'time', SimpleNamespace(sleep=sleep))
    assert locks._windows_lock(3, blocking=False) is False
    assert locks._windows_lock(3, blocking=True) is True
    with pytest.raises(OSError, match='IO error'):
        locks._windows_lock(3, blocking=True)
    assert attempt.call_args_list == [call(3, 2, 1)] * 4
    sleep.assert_called_once()
