"""Test a private Inductor cache across fresh planner processes on one GPU."""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


WINNER = 'optimized_tree_bf16_safe_hoist_merge'
PARENT = 'optimized_tree_bf16_safe'
FIELDS = ('actions', 'std', 'cost')
SCENES = (12, 6, 20)
ARMS = ('primer', 'clean_1', 'restored_1', 'restored_2', 'clean_2')
SEED = 47


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def footprint(path):
    sizes = [f.stat().st_size for f in path.rglob('*') if f.is_file()]
    return {'files': len(sizes), 'bytes': sum(sizes)}


def encode_outputs(output):
    record = {}
    for field in FIELDS:
        tensor = output[field].detach().cpu().contiguous()
        if not tensor.isfinite().all().item():
            raise ValueError('Nonfinite planner output: ' + field)
        values = tensor.numpy()
        record[field] = dict(shape=list(values.shape), dtype=str(values.dtype),
                             sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                             values=values.reshape(-1).tolist())
    return record


def output_difference(a, b):
    out = {}
    for field in FIELDS:
        left, right = a[field], b[field]
        if left['shape'] != right['shape'] or left['dtype'] != right['dtype']:
            raise ValueError('Output shape or dtype changed: ' + field)
        out[field] = max(abs(x-y) for x, y in zip(left['values'], right['values']))
    return out


def measure(policy, repetitions, target):
    start = time.perf_counter()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'lewm'))
    import random
    import torch
    import benchmark as B
    import model as M
    import precision_track as PT
    from torch._dynamo.utils import counters

    device = 'cuda:0'
    torch.set_num_threads(4)
    torch.manual_seed(20261211)
    torch.cuda.set_device(device)
    with PT.benchmark_reference_precision(device):
        model = M.load_model(device)
        pairs = {scene: M.image_pair(scene) for scene in SCENES}
        torch.cuda.synchronize(device)
        setup_ms = 1000 * (time.perf_counter() - start)

        def request(scene):
            torch.cuda.synchronize(device)
            before = time.perf_counter()
            output = B.run(model, pairs[scene], SEED, policy)
            torch.cuda.synchronize(device)
            return output, 1000 * (time.perf_counter() - before)

        first, first_ms = request(12)
        runner = B._RUNNER_CACHE[(id(model), policy, 1)]
        if not runner.used_compile or first['rounds_run'] != 30 or torch._dynamo.config.disable:
            raise RuntimeError('Expected the unchanged, compiled 30-round CUDA planner')
        # Include the fast path and fixed checkpoint, without distributing compiler artifacts.
        record = dict(policy=policy, pid=os.getpid(), torch=torch.__version__, cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(device), setup_ms=setup_ms, first_ms=first_ms,
                      checkpoint_sha256=M.SHA256['weights.pt'], used_compile=True, rounds=30,
                      first_output=encode_outputs(first), seed=SEED, warm_repetitions=repetitions,
                      compile_threads=torch._inductor.config.compile_threads,
                      cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
        samples = {scene: [] for scene in SCENES}
        outputs = {12: record['first_output']}
        repeat_diff = {f: 0.0 for f in FIELDS}
        for scene in SCENES:
            output, _ = request(scene)
            if scene not in outputs:
                outputs[scene] = encode_outputs(output)
        rng = random.Random(20261211)
        for _ in range(repetitions):
            order = list(SCENES)
            rng.shuffle(order)
            for scene in order:
                result, ms = request(scene)
                samples[scene].append(ms)
                diff = output_difference(encode_outputs(result), outputs[scene])
                for f in FIELDS:
                    repeat_diff[f] = max(repeat_diff[f], diff[f])
        record.update(warm_ms=samples, outputs=outputs, max_abs_diff_across_repetitions=repeat_diff,
                      inductor_counters={str(k): v for k,v in counters['inductor'].items() if isinstance(v, int)})
        save(target, record)


def compare(a, b):
    """Contrast b against a. Ratios below one indicate a shorter duration."""
    out = {}
    for scene, plans in a['outputs'].items():
        sa, sb = a['warm_ms'][scene], b['warm_ms'][scene]
        ma, mb = statistics.median(sa), statistics.median(sb)
        out[scene] = dict(clean_warm_median_ms=ma, restored_warm_median_ms=mb,
                          warm_median_ratio=mb/ma, output_max_abs_diff=output_difference(plans,b['outputs'][scene]),
                          all_output_bytes_equal=all(plans[f]['sha256'] == b['outputs'][scene][f]['sha256']
                                                     for f in FIELDS))
    return dict(clean_first_s=a['first_ms']/1000, restored_first_s=b['first_ms']/1000,
                first_speedup=a['first_ms']/b['first_ms'], scenes=out)


def summarize(directory):
    manifest = json.loads((directory/'progress.json').read_text())
    arms = {arm: json.loads((directory/(arm+'.json')).read_text())
            for arm, stage in manifest['stages'].items() if stage['status'] == 'completed'}
    pairs = {str(i): compare(arms['clean_'+str(i)], arms['restored_'+str(i)]) for i in (1,2)
             if 'clean_'+str(i) in arms and 'restored_'+str(i) in arms}
    primer = {arm: compare(arms['primer'], arms[arm]) for arm in ('restored_1', 'restored_2')
              if 'primer' in arms and arm in arms}
    report = dict(completed=list(arms), candidate_paired_restarts=pairs, restored_vs_cache_producer=primer,
                  cache_construction_first_s=arms['primer']['first_ms']/1000 if 'primer' in arms else None,
                  fresh_process_pids={arm: x['pid'] for arm,x in arms.items()},
                  note='Warm ratios describe these fresh processes on one physical GPU. No closed-loop quality was measured.')
    if len(pairs) == 2:
        all_scenes = [s for pair in pairs.values() for s in pair['scenes'].values()]
        producer_scenes = [s for pair in primer.values() for s in pair['scenes'].values()]
        flags = dict(faster_first_call_in_both_pairs=all(p['first_speedup']>1 for p in pairs.values()),
                     unchanged_outputs_vs_clean=all(s['all_output_bytes_equal'] for s in all_scenes),
                     unchanged_outputs_vs_cache_producer=all(s['all_output_bytes_equal'] for s in producer_scenes),
                     warm_medians_within_three_percent=all(0.97<=s['warm_median_ratio']<=1.03 for s in all_scenes),
                     repeat_outputs_numerically_stable=all(max(arms[k]['max_abs_diff_across_repetitions'].values())==0
                                                            for k in ARMS))
        report['checks']=flags
        report['met_all_prespecified_checks']=all(flags.values())
    if 'parent_clean' in arms and 'parent_restored' in arms:
        report['parent_control']=compare(arms['parent_clean'], arms['parent_restored'])
    save(directory/'summary.json',report)
    return report


def run(directory, cache_parent, seconds, repetitions, parent_if_seconds):
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'progress.json').exists():
        raise ValueError('Choose a new output directory for each independent trial')
    deadline = time.monotonic()+seconds
    data = dict(policy=WINNER, schedule=list(ARMS), max_seconds=seconds, stages={},
                source_revision=os.environ.get('LEWM_SOURCE_REVISION'), stop_reason=None)
    cache_parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='planner-cache-',dir=cache_parent) as private:
        scratch=Path(private).resolve()
        active, snapshot = scratch/'active', scratch/'snapshot'
        for arm in (*ARMS,'parent_clean','parent_restored'):
            optional = arm.startswith('parent_')
            remaining = deadline-time.monotonic()
            if arm=='parent_clean' and (not parent_if_seconds or remaining<parent_if_seconds):
                data['stop_reason']='Optional parent omitted by time budget'
                break
            if remaining<30:
                data['stop_reason']='Reached time budget'
                break
            restored='restored' in arm
            policy=PARENT if optional else WINNER
            if restored:
                shutil.copytree(snapshot,active)
            else:
                active.mkdir()
            initial=footprint(active)
            if restored != (initial['files']>0):
                raise RuntimeError('Incorrect cache state at process start')
            env=dict(os.environ, TORCHINDUCTOR_CACHE_DIR=str(active),TRITON_CACHE_DIR=str(active/'triton'),
                     TORCHINDUCTOR_FX_GRAPH_CACHE='1',TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE='0',
                     TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE='0',TORCHINDUCTOR_FORCE_DISABLE_CACHES='0',
                     CUDA_CACHE_PATH=str(scratch/'cuda-driver'))
            stage=data['stages'][arm]=dict(status='running',policy=policy,cache_before=initial)
            save(directory/'progress.json',data)
            print('Starting',arm,policy,'with',initial['files'],'cache files',flush=True)
            before=time.monotonic()
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'child','--policy',policy,
                 '--repetitions',str(repetitions),'--output',str(directory/(arm+'.json'))]
            try:
                with (directory/(arm+'.log')).open('w',encoding='utf8') as log:
                    subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,
                                   timeout=max(1,deadline-time.monotonic()-10))
            except (subprocess.SubprocessError,OSError) as exc:
                stage.update(status='failed',error=repr(exc))
                data['stop_reason']='Child failed or timed out'
                break
            stage.update(status='completed',process_wall_s=time.monotonic()-before,cache_after=footprint(active))
            save(directory/'progress.json',data)
            summarize(directory)
            if arm in ('primer','parent_clean'):
                if snapshot.exists():
                    shutil.rmtree(snapshot)
                active.rename(snapshot)
            else:
                shutil.rmtree(active)  # Only the private working copy beneath TemporaryDirectory.
    save(directory/'progress.json',data)
    report=summarize(directory)
    print(json.dumps({k:report.get(k) for k in ('completed','checks','met_all_prespecified_checks')},indent=2))
    return 0 if all(arm in report['completed'] for arm in ARMS) else 2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='mode',required=True)
    for mode in ('run','child','summarize'):
        p=sub.add_parser(mode)
        p.add_argument('--output',type=Path,required=True)
        if mode != 'summarize':
            p.add_argument('--repetitions',type=int,default=25)
        if mode=='run':
            p.add_argument('--cache-root',type=Path,required=True)
            p.add_argument('--max-seconds',type=int,default=1680)
            p.add_argument('--parent-if-seconds',type=int,default=420)
        if mode=='child':
            p.add_argument('--policy',choices=[WINNER,PARENT],required=True)
    args=parser.parse_args()
    if getattr(args,'repetitions',1)<1:
        parser.error('--repetitions must be positive')
    if args.mode=='summarize':
        print(json.dumps(summarize(args.output.resolve()),indent=2))
        return 0
    if args.mode=='child':
        measure(args.policy,args.repetitions,args.output.resolve())
        return 0
    return run(args.output.resolve(),args.cache_root.resolve(),args.max_seconds,args.repetitions,args.parent_if_seconds)


if __name__=='__main__':
    sys.exit(main())
