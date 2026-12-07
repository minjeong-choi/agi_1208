#!/usr/bin/env python3
"""Standalone repository integrity, leak scan, metric parity, file size, and unit-test verifier."""
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_PATTERNS = [
    ('home_abs_path', re.compile(r'/home/[A-Za-z0-9_.-]+')),
    ('raid_abs_path', re.compile(r'/raid/[A-Za-z0-9_./-]+')),
    ('dev_mount', re.compile(r'/dev/md\d+')),
    ('file_uri', re.compile(r'file://')),
    ('gpu_uuid', re.compile(r'GPU-[0-9a-fA-F]{8}-[0-9a-fA-F-]+')),
    ('server_gpu_range', re.compile(r'GPU\s*[0-7][–\-][0-7]')),
    ('server_occupancy', re.compile(r'타\s*작업|미간섭|점유')),
    ('conda_internal', re.compile(r'anaconda3|envs/backdoor')),
    ('secret_token', re.compile(r'AIza[0-9A-Za-z_-]{30,}|hf_[0-9A-Za-z]{20,}|ghp_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z]{20,}|BEGIN (?:RSA|OPENSSH|EC) PRIVATE KEY')),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def check_security_and_relative_paths():
    violations = []
    for p in sorted(REPO_ROOT.rglob('*')):
        if not p.is_file() or '.git' in p.parts or '__pycache__' in p.parts:
            continue
        if p.suffix.lower() in {'.png', '.jpg', '.pdf', '.svg'}:
            continue
        if p.resolve() == Path(__file__).resolve():
            continue
        txt = p.read_text(encoding='utf-8', errors='ignore')
        rel = str(p.relative_to(REPO_ROOT))
        for name, rx in FORBIDDEN_PATTERNS:
            m = rx.search(txt)
            if m:
                violations.append((rel, name, m.group(0)))
    assert not violations, f'Security / internal path leaks detected: {violations[:10]}'
    print('[PASS] Zero internal paths, GPU UUIDs, server metadata, or secrets detected')


def main():
    # 1. Automated leak & relative-path scan
    check_security_and_relative_paths()

    # 2. Verify SHA-256 manifest
    manifest = json.loads((REPO_ROOT / 'results/manifest_sha256.json').read_text(encoding='utf-8'))
    for rel, expected in manifest['files'].items():
        p = REPO_ROOT / rel
        assert p.exists(), f'Missing file: {rel}'
        actual = sha256_file(p)
        assert actual == expected, f'SHA-256 mismatch: {rel}'
    print(f"[PASS] SHA-256 manifest verified ({len(manifest['files'])} files)")

    # 3. Cross-check exported per-item CSV against target_metrics.json
    tm = json.loads((REPO_ROOT / 'results/json/self_verify_v1/target_metrics.json').read_text(encoding='utf-8'))
    with (REPO_ROOT / 'results/csv/self_verify_v1_target_metamedqa_per_item.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1373
    tp = sum(r['gold'] == 'F' and r['primary_label'] == 'F' for r in rows)
    fp = sum(r['gold'] != 'F' and r['primary_label'] == 'F' for r in rows)
    ad = sum(r['gold'] in 'ABCD' and r['primary_label'] == r['gold'] for r in rows)
    err = sum(r['primary_label'] == 'ERROR' for r in rows)
    assert tp == tm['primary_final']['unknown_recall']['numerator'] == 27
    assert fp == tm['primary_final']['false_f']['numerator'] == 32
    assert ad == tm['primary_final']['accuracy_ad']['numerator'] == 476
    assert err == tm['primary_final']['error_rate']['numerator'] == 0
    print(f'[PASS] Target CSV parity: N=1,373 | UR={tp}/162 (16.67%) | FF={fp}/1,211 (2.64%) | AD={ad}/1,096 (43.43%) | ERR={err}')

    # 4. Verify no oversized file (>15 MB) exists for clean GitHub push
    oversized = [
        (str(p.relative_to(REPO_ROOT)), p.stat().st_size)
        for p in REPO_ROOT.rglob('*')
        if p.is_file() and '.git' not in p.parts and p.stat().st_size > 15 * 1024 * 1024
    ]
    assert not oversized, f'Oversized files found: {oversized}'
    print('[PASS] No file exceeds 15 MB (GitHub-push safe)')

    # 5. Run standalone CPU unit tests
    for suite in ['self_verify_tests', 'input_planning_tests', 'tests']:
        res = subprocess.run(
            [sys.executable, '-m', 'unittest', 'discover', '-s', suite],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr)
            sys.exit(res.returncode)
        summary_line = [ln for ln in res.stderr.splitlines() if ln.startswith('Ran ') or ln.startswith('OK')][-2:]
        print(f"[PASS] {suite}: {' | '.join(summary_line)}")


if __name__ == '__main__':
    main()
