"""Plain JSON replay, inode sharing and atomic metadata publication."""
from concurrent.futures import ThreadPoolExecutor
import errno
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from final_exam.multi_circuit.artifacts_pin import (
    maybe_write_shared_json_pin, shared_json_artifacts_pin)


class SharedJsonArtifactsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.pool = self.root / 'data_pin' / 'artifacts_pin'
        self.value = {'fit_ids': {'parameters': ['节点:' + str(i) for i in range(100)]},
                      'mean': [0., 1.5], 'missing': None, 'flag': True}

    def output(self, trial):
        return self.root / trial / 'preprocessing_pin.json'

    def test_same_value_shares_disk_but_remains_plain_json(self):
        a, b = self.output('a'), self.output('b')
        with shared_json_artifacts_pin(self.pool):
            self.assertTrue(maybe_write_shared_json_pin(a, self.value))
            # Different dictionary insertion order is semantically equivalent.
            self.assertTrue(maybe_write_shared_json_pin(b, dict(reversed(list(self.value.items())))))
        self.assertEqual(json.loads(a.read_text(encoding='utf-8')), self.value)
        self.assertEqual(json.loads(b.read_text(encoding='utf-8')), self.value)
        self.assertTrue(os.path.samefile(a, b))
        self.assertFalse(a.is_symlink())
        self.assertEqual(len(list(self.pool.glob('*.json'))), 1)
        if os.name != 'nt':
            self.assertEqual(a.stat().st_mode & 0o222, 0)
        self.assertFalse(list(self.root.rglob('*.tmp')))

    def test_changed_target_replaces_inode_without_mutating_existing_links(self):
        a, b = self.output('a'), self.output('b')
        changed = dict(self.value, new_key='new experiment metadata')
        with shared_json_artifacts_pin(self.pool):
            maybe_write_shared_json_pin(a, self.value)
            maybe_write_shared_json_pin(b, self.value)
            maybe_write_shared_json_pin(a, changed)
        self.assertEqual(json.loads(a.read_text(encoding='utf-8')), changed)
        self.assertEqual(json.loads(b.read_text(encoding='utf-8')), self.value)
        self.assertFalse(os.path.samefile(a, b))

    def test_context_opt_in_names_nested_and_reset(self):
        target = self.output('a')
        self.assertFalse(maybe_write_shared_json_pin(target, self.value))
        with shared_json_artifacts_pin(self.pool):
            self.assertFalse(maybe_write_shared_json_pin(target.with_name('history_pin.json'), self.value))
            with shared_json_artifacts_pin(None):
                self.assertFalse(maybe_write_shared_json_pin(target, self.value))
            self.assertTrue(maybe_write_shared_json_pin(target, self.value))
        self.assertFalse(maybe_write_shared_json_pin(self.output('b'), self.value))
        self.assertFalse(self.output('b').exists())

    def test_atomic_json_routes_only_active_metadata(self):
        from experiments.op_transfer.resume import atomic_json
        a, b = self.output('a'), self.output('b')
        with shared_json_artifacts_pin(self.pool):
            atomic_json(a, self.value)
            atomic_json(b, self.value)
            report = a.with_name('test_pin.json')
            atomic_json(report, self.value)
        self.assertTrue(os.path.samefile(a, b))
        self.assertEqual(json.loads(report.read_text(encoding='utf-8')), self.value)
        self.assertIn('\n  ', report.read_text(encoding='utf-8'))  # Existing pretty-JSON format.
        single = self.output('single')
        atomic_json(single, self.value)
        self.assertFalse(os.path.samefile(single, a))
        self.assertIn('\n  ', single.read_text(encoding='utf-8'))

    def test_failed_serialization_keeps_previous_artifact(self):
        target = self.output('a')
        with shared_json_artifacts_pin(self.pool):
            maybe_write_shared_json_pin(target, self.value)
            before = target.read_bytes()
            with self.assertRaises(ValueError):
                maybe_write_shared_json_pin(target, {'mean': float('nan')})
        self.assertEqual(target.read_bytes(), before)
        self.assertFalse(list(self.root.rglob('*.tmp')))

    def test_failed_target_publish_keeps_previous_artifact(self):
        target = self.output('a')
        with shared_json_artifacts_pin(self.pool):
            maybe_write_shared_json_pin(target, self.value)
            before = target.read_bytes()
            with patch('final_exam.multi_circuit.artifacts_pin.os.replace',
                       side_effect=OSError(errno.ENOSPC, 'simulated full disk')):
                with self.assertRaises(OSError):
                    maybe_write_shared_json_pin(target, dict(self.value, changed=True))
        self.assertEqual(target.read_bytes(), before)
        self.assertFalse(list(self.root.rglob('*.tmp')))

    def test_cross_filesystem_copy_is_explicit_and_readable(self):
        target = self.output('a')
        real_link = os.link
        def link(source, destination, *args, **kwargs):
            if Path(destination).parent == target.parent:
                raise OSError(errno.EXDEV, 'simulated cross-device link')
            return real_link(source, destination, *args, **kwargs)
        with shared_json_artifacts_pin(self.pool), patch(
                'final_exam.multi_circuit.artifacts_pin.os.link', side_effect=link):
            with self.assertWarnsRegex(RuntimeWarning, 'additional disk space'):
                maybe_write_shared_json_pin(target, self.value)
        blob = next(self.pool.glob('*.json'))
        self.assertEqual(json.loads(target.read_text(encoding='utf-8')), self.value)
        self.assertFalse(os.path.samefile(blob, target))
        self.assertFalse(list(self.root.rglob('*.tmp')))

    def test_windows_volume_without_hardlinks_publishes_plain_json(self):
        error = OSError(errno.EINVAL, 'volume has no hard link support')
        error.winerror = 50
        target = self.output('复制')
        with shared_json_artifacts_pin(self.pool), patch('os.link', side_effect=error):
            with self.assertWarnsRegex(RuntimeWarning, 'additional disk space'):
                maybe_write_shared_json_pin(target, self.value)
        self.assertEqual(json.loads(target.read_text(encoding='utf-8')), self.value)
        self.assertFalse(list(self.pool.iterdir()))
        self.assertFalse(list(self.root.rglob('*.tmp')))

    def test_corrupted_shared_blob_is_rejected(self):
        a, b = self.output('a'), self.output('b')
        with shared_json_artifacts_pin(self.pool):
            maybe_write_shared_json_pin(a, self.value)
            blob = next(self.pool.glob('*.json'))
            blob.chmod(0o644)
            blob.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                maybe_write_shared_json_pin(b, self.value)
        self.assertFalse(b.exists())

    def test_concurrent_publish_and_pool_removal_preserve_outputs(self):
        def writer(index):
            target = self.output(str(index))
            with shared_json_artifacts_pin(self.pool):
                maybe_write_shared_json_pin(target, self.value)
            return target
        with ThreadPoolExecutor(max_workers=4) as pool:
            paths = list(pool.map(writer, range(8)))
        self.assertEqual(len(list(self.pool.glob('*.json'))), 1)
        self.assertTrue(all(os.path.samefile(paths[0], p) for p in paths))
        # These are hardlinks: moving a campaign or deleting a cache entry must
        # never leave a dangling data reference in an existing trial.
        next(self.pool.glob('*.json')).unlink()
        self.assertEqual(json.loads(paths[0].read_text(encoding='utf-8')), self.value)
        self.assertFalse(list(self.root.rglob('*.tmp')))


if __name__ == '__main__':
    unittest.main()
