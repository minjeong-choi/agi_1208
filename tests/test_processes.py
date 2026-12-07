"""CPU subprocess checks for worker lifetime and the global resource lock."""
import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from gemma_abstention import parallel
from gemma_abstention.storage import exclusive_lock


ROOT = Path(__file__).resolve().parent.parent
CHILD = """
import os, sys, time
from pathlib import Path
marker = Path(sys.argv[1])
temporary = marker.with_suffix('.tmp')
temporary.write_text(str(os.getpid()))
temporary.replace(marker)
time.sleep(45)
"""
WRAPPER = """
import json, sys, time
from pathlib import Path
from gemma_abstention.parallel import run_workers
commands, logs, lock, ready, markers = json.loads(sys.argv[1])
def report(processes):
    deadline = time.monotonic() + 5
    while not all(Path(path).exists() for path in markers):
        if time.monotonic() >= deadline:
            raise RuntimeError('CPU children did not start')
        time.sleep(.01)
    if not Path(ready).exists():
        temporary = Path(ready).with_suffix('.tmp')
        temporary.write_text(json.dumps([process.pid for process in processes]))
        temporary.replace(ready)
run_workers(commands, logs, lock, progress_callback=report, poll_interval=.02)
"""


def wait_until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(.01)
    return predicate()


def live_process(pid):
    """Orphan zombies have released their FDs and cannot continue computing."""
    try:
        state = Path('/proc') / str(pid) / 'stat'
        return state.read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def cleanup_wrapper(process, markers):
    if process.poll() is None:
        process.kill()
    process.wait(timeout=5)
    for marker in markers:
        if marker.exists():
            pid = int(marker.read_text())
            if live_process(pid):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
                wait_until(lambda: not live_process(pid))
    process.stdout.close()


@unittest.skipUnless(sys.platform.startswith('linux'), 'requires Linux flock/process semantics')
class WorkerProcesses(unittest.TestCase):
    def worker_fixture(self, root, count):
        markers = [root / ('child-' + str(index) + '.pid') for index in range(count)]
        commands = [[sys.executable, '-c', CHILD, str(marker)] for marker in markers]
        logs = [root / ('child-' + str(index) + '.log') for index in range(count)]
        return markers, commands, logs

    def wrapper(self, root, count):
        markers, commands, logs = self.worker_fixture(root, count)
        lock = root / 'gpu.lock'
        ready = root / 'ready.json'
        payload = [commands, list(map(str, logs)), str(lock), str(ready), list(map(str, markers))]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(ROOT))
        process = subprocess.Popen([sys.executable, '-c', WRAPPER, json.dumps(payload)],
                                   cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        started = wait_until(lambda: ready.exists() or process.poll() is not None)
        if not started or not ready.exists():
            process.kill()
            output = process.communicate(timeout=5)[0]
            cleanup_wrapper(process, markers)
            self.fail('CPU worker wrapper failed to start: ' + output)
        return process, lock, json.loads(ready.read_text()), markers

    def test_failed_progress_callback_reaps_children_before_unlock(self):
        self.assertTrue(callable(getattr(parallel, 'run_workers', None)), 'run_workers is required')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            markers, commands, logs = self.worker_fixture(root, 4)
            lock = root / 'gpu.lock'
            children = []

            def fail_after_children_start(processes):
                children[:] = processes
                self.assertTrue(wait_until(lambda: all(marker.exists() for marker in markers)))
                with self.assertRaises(RuntimeError):
                    with exclusive_lock(lock):
                        pass
                raise RuntimeError('synthetic progress failure')

            try:
                with self.assertRaisesRegex(RuntimeError, 'synthetic progress failure'):
                    parallel.run_workers(commands, logs, lock,
                                         progress_callback=fail_after_children_start, poll_interval=.02)
                self.assertEqual(len(children), 4)
                self.assertTrue(all(process.returncode is not None for process in children),
                                'helper must wait for every child before returning')
                self.assertTrue(all(not live_process(process.pid) for process in children))
                with exclusive_lock(lock):
                    pass
            finally:
                for process in children:
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=5)

    def test_sigterm_reaps_children_before_releasing_lock(self):
        self.assertTrue(callable(getattr(parallel, 'run_workers', None)), 'run_workers is required')
        with tempfile.TemporaryDirectory() as tmp:
            process, lock, children, markers = self.wrapper(Path(tmp), 2)
            try:
                process.send_signal(signal.SIGTERM)
                process.wait(timeout=10)
                self.assertTrue(all(not live_process(pid) for pid in children),
                                'SIGTERM left a live worker after parent exit')
                with exclusive_lock(lock):
                    pass
            finally:
                cleanup_wrapper(process, markers)

    def test_sigkill_parent_keeps_lock_until_inherited_child_exits(self):
        self.assertTrue(callable(getattr(parallel, 'run_workers', None)), 'run_workers is required')
        with tempfile.TemporaryDirectory() as tmp:
            process, lock, children, markers = self.wrapper(Path(tmp), 1)
            try:
                process.kill()
                process.wait(timeout=5)
                self.assertTrue(live_process(children[0]), 'fixture child must outlive killed parent')
                with self.assertRaises(RuntimeError):
                    with exclusive_lock(lock):
                        pass
                os.kill(children[0], signal.SIGTERM)
                self.assertTrue(wait_until(lambda: not live_process(children[0])))
                with exclusive_lock(lock):
                    pass
            finally:
                cleanup_wrapper(process, markers)


if __name__ == '__main__':
    unittest.main()
