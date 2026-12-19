"""Deduplicate large, immutable JSON metadata without changing its file format.

The pool is opt-in and process/context local. Each public artifact is a regular
JSON hardlink, so existing readers and moving a whole campaign continue to work.
No tensors, training options or model identities are transformed here.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import warnings


_STORE = ContextVar('multi_circuit_shared_json_store_pin', default=None)
_NAMES = frozenset({'preprocessing_pin.json', 'manifest_pin.json',
                    'cohort_pin.json', 'pin_schema_pin.json'})
_COPY_ERRORS = {getattr(errno, name) for name in
                ('EXDEV', 'EPERM', 'EACCES', 'EMLINK', 'ENOTSUP', 'EOPNOTSUPP')
                if hasattr(errno, name)}


def _link_unsupported(error):
    return getattr(error, 'winerror', None) in (1, 17, 50, 1142)


@contextmanager
def shared_json_artifacts_pin(store_root):
    """Use a campaign-local metadata pool for writes in this context only."""
    root = Path(store_root).resolve() if store_root is not None else None
    token = _STORE.set(root)
    try:
        yield root
    finally:
        _STORE.reset(token)


def _fsync_directory(path):
    if not hasattr(os, 'O_DIRECTORY'):
        return
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            os.fsync(descriptor)
        except OSError as error:
            if error.errno not in (errno.EINVAL, errno.ENOTSUP):
                raise
    finally:
        os.close(descriptor)


def _verify_blob(path, expected_digest, expected_size):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size != expected_size:
        raise ValueError(f'Shared JSON artifact changed: {path}')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected_digest:
        raise ValueError(f'Shared JSON artifact changed: {path}')


def _publish_link(blob, path):
    """Replace the destination atomically; never modify a linked inode."""
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '.',
                                             suffix='.tmp', dir=path.parent)
    os.close(descriptor)
    try:
        os.unlink(temporary)
        try:
            os.link(blob, temporary)
        except OSError as error:
            if error.errno not in _COPY_ERRORS and not _link_unsupported(error):
                raise
            warnings.warn(
                f'Cannot hardlink shared JSON to {path}; copying this artifact '
                'uses additional disk space. Keep the campaign on one filesystem.',
                RuntimeWarning, stacklevel=3)
            with blob.open('rb') as source, open(temporary, 'xb') as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
                target.flush()
                os.fsync(target.fileno())
            if os.name != 'nt':
                os.chmod(temporary, 0o444)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def maybe_write_shared_json_pin(path, value):
    """Write eligible metadata and return True; otherwise leave it untouched.

    JSON is streamed, hashed and fsynced before either the pool entry or public
    path is published. Existing content-addressed blobs are verified, never
    overwritten. Concurrent writers can safely publish the same blob.
    """
    root = _STORE.get()
    path = Path(path)
    if root is None or path.name not in _NAMES:
        return False
    root.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.metadata_', suffix='.tmp', dir=root)
    try:
        digest, size = hashlib.sha256(), 0
        encoder = json.JSONEncoder(sort_keys=True, separators=(',', ':'),
                                   ensure_ascii=False, allow_nan=False)
        with os.fdopen(descriptor, 'wb', buffering=1024 * 1024) as stream:
            for text in encoder.iterencode(value):
                chunk = text.encode('utf-8')
                stream.write(chunk)
                digest.update(chunk)
                size += len(chunk)
            stream.write(b'\n')
            digest.update(b'\n')
            size += 1
            stream.flush()
            os.fsync(stream.fileno())
        key = digest.hexdigest()
        blob = root / (key + '.json')
        # On Windows the read-only attribute applies to every link, so
        # setting it would break cleanup and future atomic replacements.
        if os.name != 'nt':
            os.chmod(temporary, 0o444)
        try:
            os.link(temporary, blob)
        except FileExistsError:
            _verify_blob(blob, key, size)
        except OSError as error:
            if not _link_unsupported(error):
                raise
            # A Windows volume may not support hard links at all.
            blob = Path(temporary)
        else:
            _fsync_directory(root)
        _publish_link(blob, path)
        return True
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
