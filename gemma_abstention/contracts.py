"""Strict boundaries shared by inference, calibration, and independent scoring."""
import hashlib
import json
import math
import re
from dataclasses import dataclass

LABELS = 'ABCDEF'
PARSER_VERSION = 'final-eos-v1'
FEATURE_VERSION = 'raw-last-layer-last-valid-generation-header-v1'


class ContractError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise ContractError(message)


def exact_keys(obj, keys, name):
    require(isinstance(obj, dict) and set(obj) == set(keys), name + ': unexpected/missing keys')


def string(value, name, limit=None):
    require(isinstance(value, str) and len(value) > 0, name + ': nonempty string required')
    require(limit is None or len(value) <= limit, name + ': too long')
    return value


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def content_hash(obj):
    return hashlib.sha256(canonical(obj).encode('utf-8')).hexdigest()


def text_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _unique_object(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, 'duplicate JSON key: ' + key)
        out[key] = value
    return out


def strict_json(raw):
    def invalid(value):
        raise ContractError('nonfinite JSON number: ' + value)
    try:
        return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=invalid)
    except (ValueError, TypeError) as exc:
        raise ContractError('invalid JSON: ' + str(exc)) from exc


def validate_runtime(obj):
    exact_keys(obj, ['question', 'options'], 'RuntimeInput')
    string(obj['question'], 'question')
    exact_keys(obj['options'], LABELS, 'options')
    for key in LABELS:
        string(obj['options'][key], 'option ' + key)
    return {'question': obj['question'], 'options': {k: obj['options'][k] for k in LABELS}}


def project_runtime_input(record):
    exact_keys(record, ['sample_id', 'question', 'options'], 'InputRecord')
    string(record['sample_id'], 'sample_id')
    return validate_runtime({'question': record['question'], 'options': record['options']})


def validate_memo(raw, runtime, finish_reason):
    require(finish_reason == 'stop', 'R did not terminate normally')
    runtime = validate_runtime(runtime)
    obj = strict_json(raw)
    exact_keys(obj, ['goal', 'quoted_facts', 'checks', 'suspected_gaps'], 'memo')
    string(obj['goal'], 'goal', 160)
    for key in ['quoted_facts', 'checks', 'suspected_gaps']:
        require(isinstance(obj[key], list) and len(obj[key]) <= 3, key + ': max three entries')
    for key in ['quoted_facts', 'checks']:
        for value in obj[key]: string(value, key, 180)
    originals = [runtime['question']] + list(runtime['options'].values())
    for quote in obj['quoted_facts']:
        require(any(quote in original for original in originals), 'quote is not an exact substring')
    for gap in obj['suspected_gaps']:
        exact_keys(gap, ['condition', 'why_it_matters'], 'gap')
        string(gap['condition'], 'condition', 160)
        string(gap['why_it_matters'], 'why_it_matters', 180)
    return obj


def parse_final(raw, finish_reason):
    if finish_reason != 'stop' or not isinstance(raw, str):
        return None
    match = re.fullmatch(r'FINAL: ([A-F])', raw.strip())
    return match[1] if match else None


def valid_score(score):
    return type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1


@dataclass(frozen=True)
class Policy:
    mode: str
    threshold: float = None

    def __post_init__(self):
        require(self.mode in ('NEVER', 'THRESHOLD'), 'invalid policy mode')
        if self.mode == 'NEVER':
            require(self.threshold is None, 'NEVER threshold must be null')
        else:
            require(valid_score(self.threshold), 'threshold must be finite and in [0,1]')

    def as_dict(self):
        return {'mode': self.mode, 'threshold': self.threshold}

    @classmethod
    def from_dict(cls, obj):
        exact_keys(obj, ['mode', 'threshold'], 'policy')
        return cls(**obj)


def combine(native, guard_score, policy, guard_ok=True):
    require(native is None or native in tuple(LABELS), 'invalid native label')
    require(isinstance(policy, Policy), 'validated Policy required')
    result = {'native_label': native, 'final_label': native,
              'status': 'OK', 'degraded': False, 'guard_overrode': False,
              'component_failure': None, 'guard_status': 'NOT_USED', 'failure_codes': []}
    if native is None:
        result.update(status='ERROR', component_failure='BACKEND', failure_codes=['M_ERROR'])
    elif policy.mode == 'NEVER':
        pass
    elif not guard_ok:
        result.update(degraded=True, component_failure='GUARD', guard_status='ERROR', failure_codes=['G_ERROR'])
    else:
        require(valid_score(guard_score), 'guard score must be normalized before controller')
        result['guard_status'] = 'OK'
        if native != 'F' and guard_score >= policy.threshold:
            result.update(final_label='F', guard_overrode=True)
    return result
