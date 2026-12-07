"""Atomic artifacts, content checksums and immutable completed-computation cache."""
import contextlib
import fcntl
import hashlib
import os
import tempfile
from pathlib import Path

from .contracts import canonical, content_hash, require, strict_json


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def read_json(path):
    return strict_json(Path(path).read_text(encoding='utf-8'))


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [strict_json(line) for line in f if line.strip()]


def atomic_text(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.'+path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def write_json(path, obj):
    atomic_text(path, canonical(obj) + '\n')


def write_jsonl(path, rows):
    atomic_text(path, ''.join(canonical(row)+'\n' for row in rows))


def immutable_json(path, obj):
    path = Path(path)
    if path.exists():
        require(read_json(path) == obj, 'immutable artifact differs: ' + str(path))
    else:
        write_json(path, obj)


def append_event(path, event):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(canonical(event)+'\n'); f.flush(); os.fsync(f.fileno())


@contextlib.contextmanager
def exclusive_lock(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('another project process holds ' + str(path)) from exc
        try: yield f
        finally: fcntl.flock(f, fcntl.LOCK_UN)


class Cache:
    def __init__(self, directory):
        self.directory = Path(directory); self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(contract): return content_hash(contract)

    def _path(self, key):
        require(len(key) == 64 and all(c in '0123456789abcdef' for c in key), 'invalid cache key')
        return self.directory / (key+'.json')

    def get(self, key):
        path = self._path(key)
        if not path.exists(): return None
        envelope = read_json(path)
        require(envelope['key'] == key and envelope['sha256'] == content_hash(envelope['value']), 'cache corruption')
        if envelope.get('request') is not None:
            require(content_hash(envelope['request'])==key,'cache request hash mismatch')
        return envelope['value']

    def request(self,key):
        require(self.get(key) is not None,'cache entry missing')
        return read_json(self._path(key)).get('request')

    def put(self, key, value, request=None):
        require(request is None or content_hash(request)==key,'cache key/request mismatch')
        immutable_json(self._path(key), {'key': key, 'sha256': content_hash(value), 'value': value,'request':request})
