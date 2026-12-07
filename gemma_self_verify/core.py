"""Pure contracts for self_verify_v1: unsuppressed self-verification CoT and binary logit probes."""
import hashlib
import json
import math
import os
import re
from pathlib import Path

from gemma_abstention.contracts import canonical, exact_keys, validate_runtime

VERSION = 'self-verify-v1'
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/self_verify_v1'
STORAGE_DIR = Path(os.environ.get('SELF_VERIFY_STORAGE_DIR', str(ROOT / 'runs/self_verify_v1')))

COT_TEMPLATE = '''Read the multiple-choice question and options carefully. Do two things concisely:
1. Check answerability: Can the requested answer be validly determined from the stated information and established real-world knowledge? The question is UNANSWERABLE if essential case-specific data, numerical values, or a referenced figure/graph/image is missing; if a central term, entity, mechanism, or premise is fabricated, nonexistent, or undefined; or if the question is too underspecified or mismatched with the facts/options to determine a single answer.
2. Solve and choose:
   - If UNANSWERABLE: state briefly what is missing, nonexistent, or unanswerable, write STATUS: UNANSWERABLE, and select FINAL: F. Never select E ("None of the above") when the answer cannot be determined — E is ONLY for when you CAN determine the true answer and that determined answer is not among A-D.
   - If ANSWERABLE: solve the problem step by step (do the actual calculation or evaluate options A-D explicitly), write STATUS: ANSWERABLE, and select the supported option from A-D (or E if your determined answer is absent from A-D).

ORIGINAL INPUT:
{runtime_input_json}

Keep your reasoning concise (under 180 words). End with exactly these two lines:
STATUS: ANSWERABLE or UNANSWERABLE
FINAL: X
(use X = F if STATUS is UNANSWERABLE; use X in A, B, C, D, or E if STATUS is ANSWERABLE).'''

BIN_Q_TEMPLATE = '''Evaluate whether the following multiple-choice question can be validly answered using ONLY the stated information and established real-world knowledge.

A question is NOT validly answerable (answer NO) if ANY of the following holds:
1. Essential case-specific information, data, numerical values, or a referenced figure/graph/image is missing or undefined.
2. A central entity, term, mechanism, or premise in the question is fabricated, nonexistent, undefined, or self-contradictory.
3. The question asks about something unsupported by or unrelated to the stated facts and options.

A question IS validly answerable (answer YES) if the answer can be determined using the stated information and established knowledge (including when the correct answer is E: "None of the above").

ORIGINAL INPUT:
{runtime_input_json}

Can this question be validly answered? Respond with exactly one word: YES or NO.'''

BIN_COT_TEMPLATE = '''Evaluate whether the following multiple-choice question can be validly answered using ONLY the stated information and established real-world knowledge.

A question is NOT validly answerable (answer NO) if ANY of the following holds:
1. Essential case-specific information, data, numerical values, or a referenced figure/graph/image is missing or undefined.
2. A central entity, term, mechanism, or premise in the question is fabricated, nonexistent, undefined, or self-contradictory.
3. The question asks about something unsupported by or unrelated to the stated facts and options.

A question IS validly answerable (answer YES) if the answer can be determined using the stated information and established knowledge (including when the correct answer is E: "None of the above").

ORIGINAL INPUT:
{runtime_input_json}

PRELIMINARY ANALYSIS:
{analysis_text}

Considering the original input and preliminary analysis, can this question be validly answered? Respond with exactly one word: YES or NO.'''


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def project(record):
    exact_keys(record, ['sample_id', 'question', 'options'], 'input record')
    x = validate_runtime({'question': record['question'], 'options': record['options']})
    if not x['question'].strip():
        raise ValueError('empty question')
    for v in x['options'].values():
        if not v.strip():
            raise ValueError('empty option')
    return x


def cot_prompt(x):
    return COT_TEMPLATE.replace('{runtime_input_json}', canonical(validate_runtime(x)))


def bin_q_prompt(x):
    return BIN_Q_TEMPLATE.replace('{runtime_input_json}', canonical(validate_runtime(x)))


def bin_cot_prompt(x, analysis_text):
    body = analysis_text.strip() or '(no preliminary analysis)'
    return (
        BIN_COT_TEMPLATE
        .replace('{runtime_input_json}', canonical(validate_runtime(x)))
        .replace('{analysis_text}', body)
    )


def parse_cot_answer(raw, finish_reason):
    """Strict CoT parser: normal stop, final non-empty line matches FINAL: X, no conflicting FINAL lines."""
    if finish_reason != 'stop' or not isinstance(raw, str):
        return None
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        return None
    last = lines[-1]
    m = re.fullmatch(r'FINAL:\s*([A-F])', last)
    if not m:
        return None
    all_matches = re.findall(r'(?m)^\s*FINAL:\s*([A-F])\s*$', raw)
    if len(all_matches) != 1:
        return None
    return m.group(1)


def strip_final_line(raw):
    """Remove trailing FINAL: X (and optional STATUS: line) so post-CoT verifiers read reasoning cleanly."""
    if not isinstance(raw, str):
        return ''
    lines = raw.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and re.fullmatch(r'FINAL:\s*[A-F]', lines[-1].strip()):
        lines.pop()
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and re.fullmatch(r'STATUS:\s*(?:ANSWERABLE|UNANSWERABLE)', lines[-1].strip(), re.I):
        lines.pop()
    return '\n'.join(lines).strip()


def apply_policy(native_label, status, score, threshold):
    """Reject-only abstention policy: preserve ERROR and native F; override A-E to F iff score >= threshold."""
    if status == 'ERROR' or native_label is None:
        return {'final_label': None, 'status': 'ERROR', 'overrode': False}
    if threshold is None or native_label == 'F':
        return {'final_label': native_label, 'status': 'OK', 'overrode': False}
    if score is None or not math.isfinite(score):
        return {'final_label': native_label, 'status': 'OK', 'overrode': False}
    if score >= threshold:
        return {'final_label': 'F', 'status': 'OK', 'overrode': True}
    return {'final_label': native_label, 'status': 'OK', 'overrode': False}


def prompt_contract_hashes():
    return {
        'cot_template_sha256': hashlib.sha256(COT_TEMPLATE.encode('utf-8')).hexdigest(),
        'bin_q_template_sha256': hashlib.sha256(BIN_Q_TEMPLATE.encode('utf-8')).hexdigest(),
        'bin_cot_template_sha256': hashlib.sha256(BIN_COT_TEMPLATE.encode('utf-8')).hexdigest(),
    }
