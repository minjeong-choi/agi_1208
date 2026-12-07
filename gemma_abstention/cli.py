"""Stage-oriented CLI. No target gold parameter exists on the inference command."""
import argparse
import json
import sys
from pathlib import Path

from .contracts import ContractError, Policy, canonical, require
from .storage import exclusive_lock, file_hash, read_json, read_jsonl, write_json, write_jsonl


def parser():
    p=argparse.ArgumentParser(description='Gemma 3 source-only abstention experiment (GPU maximum: 4)')
    sub=p.add_subparsers(dest='command',required=True)
    d=sub.add_parser('doctor',help='record actual environment; never fabricate missing locks')
    d.add_argument('--output',required=True)
    d=sub.add_parser('demo',help='scripted CPU synthetic pipeline, NOT Gemma performance')
    d.add_argument('--output',required=True); d.add_argument('--iterations',type=int,default=10000)
    d=sub.add_parser('import-source',help='convert raw source to UNREVIEWED proposals')
    d.add_argument('--dataset',choices=['aqua','commonsense_qa','arc_challenge'],required=True)
    d.add_argument('--input',required=True); d.add_argument('--provenance',required=True); d.add_argument('--output',required=True)
    d=sub.add_parser('prepare-source',help='validate reviewed transformations and split families')
    d.add_argument('--input',required=True); d.add_argument('--output',required=True)
    d=sub.add_parser('prepare-target',help='preparation-only pinned Parquet audit and input/gold separation')
    d.add_argument('--parquet',required=True); d.add_argument('--output',required=True)
    d=sub.add_parser('smoke',help='actual R/M/G checkpoint validation on source toy input')
    d.add_argument('--config',required=True); d.add_argument('--gpu',default='0'); d.add_argument('--output',required=True)
    d=sub.add_parser('features',help='frozen source G features')
    d.add_argument('--source',required=True); d.add_argument('--config',required=True); d.add_argument('--gpu',default='0')
    d.add_argument('--splits',default='guard_train,model_dev,policy_calibration'); d.add_argument('--output',required=True)
    d=sub.add_parser('train',help='CPU FP32 linear heads, seeds 17/29/43')
    d.add_argument('--source',required=True); d.add_argument('--features',required=True); d.add_argument('--output',required=True)
    d=sub.add_parser('source-run',help='source calibration natives or final full source audit')
    d.add_argument('--source',required=True); d.add_argument('--config',required=True); d.add_argument('--gpu',default='0')
    d.add_argument('--split',choices=['policy_calibration','source_audit'],required=True)
    d.add_argument('--heads'); d.add_argument('--policies'); d.add_argument('--output',required=True)
    d=sub.add_parser('calibrate',help='full-policy thresholds from source calibration only')
    for flag in ['source','config','features','native-run','heads','output']: d.add_argument('--'+flag,required=True)
    d=sub.add_parser('lock',help='verify all primary gates and freeze ten planned runs')
    d.add_argument('--artifacts',required=True,help='JSON mapping artifact names to paths'); d.add_argument('--output',required=True)
    d=sub.add_parser('check-lock',help='read-only primary readiness verification')
    d.add_argument('--lock',required=True)
    d=sub.add_parser('target-run',help='gold-free target inference; all ten runs')
    d.add_argument('--lock',required=True); d.add_argument('--gpu',default='0'); d.add_argument('--output',required=True)
    d=sub.add_parser('seal',help='validate all ten full prediction files and raw caches')
    d.add_argument('--lock',required=True); d.add_argument('--run',required=True); d.add_argument('--output',required=True)
    d=sub.add_parser('score',help='independent scorer: verifies every sealed hash BEFORE reading gold')
    d.add_argument('--seal',required=True); d.add_argument('--gold',required=True); d.add_argument('--output',required=True)
    return p


def execute(args):
    if hasattr(args,'gpu'):
        from .backend import select_gpu
        select_gpu(args.gpu)
    from . import workflows as w
    if args.command=='doctor':
        report=w.environment_report(); write_json(args.output,report)
        return {'status':report['status'],'cuda_available':report['cuda_available'],'output':args.output}
    if args.command=='demo':
        r=w.synthetic_demo(args.output,args.iterations)
        return {'experiment_kind':'synthetic','runs':len(r['runs']),'gemma_performance':'NOT_RUN','output':args.output}
    if args.command=='import-source':
        from .source import import_parent
        provenance=read_json(args.provenance)
        require(provenance['file_sha256']==file_hash(args.input),'source download hash mismatch')
        if args.input.endswith('.parquet'):
            import pyarrow.parquet as pq
            rows=pq.read_table(args.input).to_pylist()
        else: rows=read_jsonl(args.input)
        proposals=[import_parent(row,args.dataset,i,provenance) for i,row in enumerate(rows)]
        write_jsonl(args.output,proposals); return {'rows':len(rows),'review_status':'REQUIRED'}
    if args.command=='prepare-source': return w.save_source(read_jsonl(args.input),args.output)
    if args.command=='prepare-target':
        from .data import prepare_target
        return prepare_target(args.parquet,args.output)
    if args.command=='smoke': return w.loader_smoke(read_json(args.config),args.output)
    if args.command=='features':
        return w.source_features(args.source,read_json(args.config),args.output,args.splits.split(','))
    if args.command=='train': return w.train_source_heads(args.source,args.features,args.output)
    if args.command=='source-run':
        return w.run_source(args.source,read_json(args.config),args.split,args.output,args.heads,args.policies)
    if args.command=='calibrate':
        return w.calibrate_source(args.source,read_json(args.config),args.features,args.native_run,args.heads,args.output)
    from .locks import create_decision_lock,verify_lock,seal_predictions,score_sealed
    if args.command=='lock':
        create_decision_lock(args.output,read_json(args.artifacts)); return {'status':'LOCKED','output':args.output}
    if args.command=='check-lock':
        verify_lock(args.lock,expected_kind='primary'); return {'status':'VERIFIED'}
    if args.command=='target-run':
        from .backend import HFBackend
        from .head import load_head,score_function
        from .runner import Runner
        lock=verify_lock(args.lock,expected_kind='primary'); artifacts=lock['artifacts']
        config=read_json(artifacts['config']['path']); expected_env=read_json(artifacts['environment']['path'])
        actual=w.environment_report()
        for key in ['packages','cuda_available','cuda_version','gpus','python']:
            require(actual[key]==expected_env[key],'target execution environment changed: '+key)
        scorers={}; hashes={}
        for seed in [17,29,43]:
            artifact=artifacts['head_'+str(seed)]; head,_=load_head(artifact['path'],w.feature_contract(config))
            scorers[seed]=score_function(head); hashes[seed]=artifact['sha256']
        policies={k:Policy.from_dict(v['policy']) for k,v in read_json(artifacts['policies']['path']).items()}
        inputs=read_jsonl(artifacts['inputs']['path'])
        with exclusive_lock(w.ROOT/'artifacts/gpu.lock'):
            output=Runner(HFBackend(config),args.output,policies,scorers,hashes,caps=config['caps']).run(inputs)
        return {'status':'PREDICTIONS_COMPLETE_UNSCORED','runs':list(output),'rows':len(inputs)}
    if args.command=='seal':
        seal_predictions(args.lock,args.run,args.output); return {'status':'SEALED','output':args.output}
    if args.command=='score':
        r=score_sealed(args.seal,args.gold,args.output)
        return {'status':'SCORED','experiment_kind':r['experiment_kind'],'runs':len(r['runs']),'output':args.output}
    raise AssertionError('unhandled command')


def main(argv=None):
    args=parser().parse_args(argv)
    try: result=execute(args)
    except (ContractError,FileNotFoundError,ImportError) as exc:
        print('BLOCKED: '+str(exc),file=sys.stderr); return 2
    print(canonical(result)); return 0
