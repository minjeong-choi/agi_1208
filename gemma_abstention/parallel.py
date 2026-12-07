"""Item-disjoint single-GPU workers, at most four; no model/data parallelism or extra candidates."""
import os
import signal
import subprocess
import time
from pathlib import Path

from .contracts import content_hash,project_runtime_input,require
from .evaluation import index_rows
from .storage import read_json,read_jsonl,write_jsonl,immutable_json,file_hash,Cache,exclusive_lock


def run_workers(commands,logpaths,lockpath,progress_callback=None,max_parallel=None,poll_interval=30):
    """Own child lifetimes while holding a project lock inherited by every child.

    Inheritance also holds the lock if this supervisor is killed without Python cleanup.
    Waves preserve per-command GPU assignments when fewer GPUs are free on resume.
    """
    require(1<=len(commands)<=4 and len(commands)==len(logpaths),'one to four worker commands/logs required')
    limit=len(commands) if max_parallel is None else max_parallel
    require(type(limit) is int and 1<=limit<=4,'maximum four active workers')
    workers=[];streams=[];previous={}
    def stop(signum,frame):raise KeyboardInterrupt('worker supervisor received signal '+str(signum))
    with exclusive_lock(lockpath) as lockfile:
        try:
            for sig in (signal.SIGINT,signal.SIGTERM):
                previous[sig]=signal.signal(sig,stop)
            for offset in range(0,len(commands),limit):
                wave=[]
                for command,logpath in zip(commands[offset:offset+limit],logpaths[offset:offset+limit]):
                    path=Path(logpath);path.parent.mkdir(parents=True,exist_ok=True)
                    stream=path.open('a');streams.append(stream)
                    worker=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,
                        cwd=Path(__file__).resolve().parent.parent,pass_fds=(lockfile.fileno(),),start_new_session=True)
                    workers.append(worker);wave.append(worker)
                while True:
                    codes=[w.poll() for w in wave]
                    if any(code is not None and code!=0 for code in codes):
                        raise RuntimeError('worker failed: '+str(codes)+'; preserve caches and inspect process logs')
                    if progress_callback:progress_callback(workers)
                    if all(code is not None for code in codes):break
                    time.sleep(poll_interval)
            return [w.returncode for w in workers]
        finally:
            for sig in previous:signal.signal(sig,signal.SIG_IGN)
            for worker in workers:
                if worker.poll() is None:
                    try:os.killpg(worker.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
            deadline=time.monotonic()+30
            for worker in workers:
                try:worker.wait(timeout=max(.01,deadline-time.monotonic()))
                except subprocess.TimeoutExpired:
                    try:os.killpg(worker.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    worker.wait()
            for stream in streams:stream.close()
            for sig,handler in previous.items():signal.signal(sig,handler)


def partition_inputs(inputs,count):
    require(count in (1,2,3,4),'maximum four inference workers')
    index_rows(inputs);parts=[[] for _ in range(count)]
    for record in sorted(inputs,key=lambda r:r['sample_id']):
        # Duplicate contents stay together, preserving a single computation/cache per input.
        digest=content_hash(project_runtime_input(record))
        parts[int(digest,16)%count].append(record)
    return parts


def merge_runs(inputs,worker_directories,output):
    require(1<=len(worker_directories)<=4,'maximum four worker directories')
    require(len({str(Path(p).resolve()) for p in worker_directories})==len(worker_directories),'duplicate worker directory')
    expected=index_rows(inputs);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifests=[read_json(Path(p)/'run_manifest.json') for p in worker_directories]
    shared={k:v for k,v in manifests[0].items() if k!='input_hash'}
    require(all({k:v for k,v in m.items() if k!='input_hash'}==shared for m in manifests),'worker computation configs differ')
    aggregate=dict(shared,input_hash=content_hash(sorted(inputs,key=lambda r:r['sample_id'])),
        execution={'mode':'disjoint_items','workers':len(worker_directories),
                   'worker_manifests':[{'path':str((Path(p)/'run_manifest.json').resolve()),
                       'sha256':file_hash(Path(p)/'run_manifest.json')} for p in worker_directories]})
    output_hash=content_hash(aggregate);merged={r['run_id']:[] for r in shared['plan']}
    first_sets=[];memos={};events=[]
    destination_cache=Cache(output/'cache')
    for worker_index,(directory,manifest) in enumerate(zip(worker_directories,manifests)):
        directory=Path(directory);worker_ids=None
        for run in shared['plan']:
            run_id=run['run_id'];rows=read_jsonl(directory/(run_id+'.jsonl'));ids=set(index_rows(rows))
            require(ids<=set(expected),'worker has extra input IDs')
            if worker_ids is None:worker_ids=ids
            require(ids==worker_ids,'worker conditions incomplete')
            for row in rows:
                require(row['config_hash']==content_hash(manifest),'worker row config mismatch')
                require(row['runtime_hash']==content_hash(project_runtime_input(expected[row['sample_id']])),'worker row input mismatch')
                require(row['condition']==run['condition'] and row['head_seed']==run['head_seed'],'worker condition mismatch')
                merged[run_id].append(dict(row,config_hash=output_hash,worker_config_hash=row['config_hash'],worker_index=worker_index))
        require(manifest['input_hash']==content_hash(sorted([expected[sid] for sid in worker_ids],key=lambda r:r['sample_id'])),
                'worker manifest input set mismatch')
        require(all(not(worker_ids & previous) for previous in first_sets),'workers overlap')
        first_sets.append(worker_ids)
        source_cache=Cache(directory/'cache')
        for path in (directory/'cache').glob('*.json'):
            key=path.stem;value=source_cache.get(key);request=source_cache.request(key)
            destination_cache.put(key,value,request)
        worker_memos=read_json(directory/'memo_validation.json');require(not(set(memos)&set(worker_memos)),'memo overlap')
        memos.update(worker_memos)
        events.extend(dict(e,worker_index=worker_index) for e in read_jsonl(directory/'attempts.jsonl'))
    require(set().union(*first_sets)==set(expected),'workers have missing inputs')
    immutable_json(output/'run_manifest.json',aggregate)
    for run_id,rows in merged.items():
        rows.sort(key=lambda r:r['sample_id']);path=output/(run_id+'.jsonl')
        if path.exists():require(read_jsonl(path)==rows,'merged results differ on resume')
        else:write_jsonl(path,rows)
    immutable_json(output/'memo_validation.json',memos)
    write_jsonl(output/'attempts.jsonl',sorted(events,key=lambda e:e.get('time',0)))
    return merged
