"""Preparation-only data readers. Target runner does not import a gold loader."""
from collections import Counter
from pathlib import Path

from .contracts import content_hash, require, validate_runtime
from .storage import file_hash, write_json, write_jsonl

TARGET_REVISION = '6b4d6ca0c4883fb67926a5eee174c3f5ba9444c7'
TARGET_SHA256 = '39d5d2e97d0fff790f696e362dcedd838f3843a26642346fbcbf4ee4ec92b0a8'
TARGET_COUNTS = dict(zip('ABCDEF', [300, 269, 294, 233, 115, 162]))


def make_records(runtimes):
    counts = Counter(); records = []; sidecars = []
    for runtime in runtimes:
        runtime = validate_runtime(runtime); digest = content_hash(runtime)
        ordinal = counts[digest]; counts[digest] += 1
        sid = digest + '-' + str(ordinal).zfill(6)
        records.append(dict(runtime, sample_id=sid))
        sidecars.append({'sample_id': sid, 'content_hash': digest, 'duplicate_ordinal': ordinal})
    return records, sidecars


def prepare_target(parquet_path, output):
    """No target model calls; verify pinned bytes AND decoded rows, preserving anomalies."""
    require(file_hash(parquet_path) == TARGET_SHA256, 'pinned target Parquet checksum mismatch')
    import pyarrow.parquet as pq
    rows = pq.read_table(parquet_path).to_pylist()
    require(len(rows) == 1373, 'unexpected target row count')
    runtimes = [validate_runtime({'question': r['question'], 'options': r['options']}) for r in rows]
    labels = [r['answer_idx'] for r in rows]
    require(dict(Counter(labels)) == TARGET_COUNTS, 'target label aggregate mismatch')
    inputs, identities = make_records(runtimes)
    gold = [{'sample_id': r['sample_id'], 'gold': label, 'family_id': i['content_hash']}
            for r,i,label in zip(inputs, identities, labels)]
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), 'target preparation output must be empty')
    write_jsonl(output/'target_inputs.jsonl', sorted(inputs, key=lambda x:x['sample_id']))
    write_jsonl(output/'target_gold.jsonl', sorted(gold, key=lambda x:x['sample_id']))
    (output/'target_gold.jsonl').chmod(0o600)
    write_jsonl(output/'identity_sidecar.jsonl', identities)
    lock = {'dataset': 'maximegmd/MetaMedQA', 'revision': TARGET_REVISION, 'parquet_sha256': TARGET_SHA256,
            'rows_verified': True, 'row_count': len(rows), 'label_counts': dict(Counter(labels)),
            'input_sha256': file_hash(output/'target_inputs.jsonl'), 'gold_sha256': file_hash(output/'target_gold.jsonl'),
            'original_strings_preserved': True, 'ordering': 'content_hash',
            'firewall': 'separate files; same-user OS isolation NOT established'}
    write_json(output/'data_lock.json', lock)
    write_json(output/'exposure_log.json', {
        'historical_exposure': 'Public target inputs and labels were exposed during the design/data audit.',
        'this_action': 'Pinned Parquet byte and row integrity preparation; no Gemma inference or model selection.',
        'blind_researcher_claim': False, 'pretraining_contamination_claim': False})
    return lock
