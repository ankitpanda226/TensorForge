#!/usr/bin/env python3
"""Repeated GPU GEMM measurements. Run only inside a GPU allocation on COOK."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import time

CUSTOM_KERNELS = ('naive', 'tiled16', 'tiled32', 'register64')
KERNELS = CUSTOM_KERNELS + ('cublas','auto')
SHAPES = ((64,64,64), (128,128,128), (256,256,256), (512,512,512),
          (1024,1024,1024), (127,129,33), (257,255,65),
          (1024,64,256), (64,1024,256), (64,64,1024))
# Frozen before measuring the shape-v1 policy on these shapes.
HELDOUT_SHAPES = ((32,32,64), (96,96,96), (128,64,1024), (192,192,192),
                 (384,384,384), (511,513,129), (1024,128,256),
                 (128,1024,256), (63,65,17), (256,256,1024))
FIELDS = ('trial', 'seed', 'iterations', 'order', 'kernel', 'm', 'n', 'k',
          'ms', 'gflops', 'max_abs_error','implementation')

def now():
    return datetime.now(timezone.utc).isoformat()

def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)

def parse_output(output, shape):
    reader = csv.DictReader(io.StringIO(output))
    expected = ('kernel','m','n','k','ms','gflops','max_abs_error','implementation')
    if tuple(reader.fieldnames or ()) != expected:
        raise ValueError('unexpected benchmark CSV header')
    rows = list(reader)
    if len(rows) != len(KERNELS) or sorted(r['kernel'] for r in rows) != sorted(KERNELS):
        raise ValueError('missing or duplicate kernel result')
    for row in rows:
        valid_implementations=CUSTOM_KERNELS if row['kernel']=='auto' else (row['kernel'],)
        if row['implementation'] not in valid_implementations:
            raise ValueError('invalid implementation for kernel label')
        if tuple(int(row[key]) for key in ('m','n','k')) != tuple(shape):
            raise ValueError('benchmark shape mismatch')
        for key in ('ms','gflops','max_abs_error'):
            row[key] = float(row[key])
            if not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError('invalid numeric result: ' + key)
        if row['ms'] <= 0 or row['gflops'] <= 0:
            raise ValueError('nonpositive timing or throughput')
        calculated = 2 * math.prod(shape) / (row['ms'] * 1e6)
        if not math.isclose(row['gflops'], calculated, rel_tol=1e-4):
            raise ValueError('throughput inconsistent with shape/timing')
    return rows

def quantile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered)-1)*fraction
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi]-ordered[lo])*(index-lo)

def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(int(row[x]) for x in ('m','n','k')) + (row['kernel'],)
        groups.setdefault(key, []).append(row)
    summaries = []
    for key, samples in sorted(groups.items()):
        implementations={row['implementation'] for row in samples}
        if len(implementations)!=1:
            raise ValueError('implementation changed across trials')
        times = [float(row['ms']) for row in samples]
        median = statistics.median(times)
        m,n,k,kernel = key
        summaries.append(dict(m=m,n=n,k=k,kernel=kernel,implementation=next(iter(implementations)),trials=len(times),
            median_ms=median,min_ms=min(times),p25_ms=quantile(times,.25),
            p75_ms=quantile(times,.75),max_ms=max(times),
            median_gflops=2*m*n*k/(median*1e6),
            max_abs_error=max(float(r['max_abs_error']) for r in samples)))
    for row in summaries:
        shape = (row['m'],row['n'],row['k'])
        peers = {r['kernel']:r['median_ms'] for r in summaries
                 if (r['m'],r['n'],r['k']) == shape}
        row['speedup_vs_naive'] = peers['naive']/row['median_ms']
        row['fraction_of_cublas_throughput'] = peers['cublas']/row['median_ms']
        row['regret_vs_best_custom'] = row['median_ms']/min(peers[k] for k in CUSTOM_KERNELS)
    return summaries

def run_suite(executable, destination, trials=6, iterations=50, shapes=SHAPES,
              shuffle_seed=20261129, timeout=120, profile='custom'):
    if not 1 <= trials <= 100 or not 1 <= iterations <= 10000:
        raise ValueError('invalid trial/iteration count')
    if not shapes or any(len(shape)!=3 or any(not 1<=size<=4096 for size in shape) for shape in shapes):
        raise ValueError('invalid benchmark shapes')
    executable = Path(executable).resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    raw = destination/'raw'
    raw.mkdir()
    tasks = [dict(shape=list(shape),trial=trial,seed=1000+trial,
                  order=(trial-1)%len(KERNELS)+1,iterations=iterations)
             for shape in shapes for trial in range(1,trials+1)]
    random.Random(shuffle_seed).shuffle(tasks)
    manifest = dict(status='running',start_utc=now(),executable=str(executable),
        executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),
        shuffle_seed=shuffle_seed,profile=profile,kernels=list(KERNELS),tasks=tasks,completed_trials=0,
        timing='CUDA events; each sample averages iterations after 3 warmup calls')
    manifest_path = destination/'manifest.json'
    save_json(manifest_path, manifest)
    samples = []
    try:
        with (destination/'trials.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            stream.flush()
            for index, task in enumerate(tasks,1):
                command = [str(executable), *map(str,task['shape']), '--seed',str(task['seed']),
                           '--iterations',str(iterations),'--order',str(task['order'])]
                label = '%03d_%s_trial%d' % (index,'x'.join(map(str,task['shape'])),task['trial'])
                start = time.monotonic()
                try:
                    completed = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
                except subprocess.TimeoutExpired as error:
                    for suffix, value in (('stdout.csv',error.stdout),('stderr.log',error.stderr)):
                        if isinstance(value,bytes): value=value.decode(errors='replace')
                        (raw/(label+'.'+suffix)).write_text(value or '')
                    raise RuntimeError('trial timed out: '+label) from error
                (raw/(label+'.stdout.csv')).write_text(completed.stdout)
                (raw/(label+'.stderr.log')).write_text(completed.stderr)
                save_json(raw/(label+'.json'),dict(command=command,returncode=completed.returncode,
                          wall_seconds=time.monotonic()-start))
                if completed.returncode:
                    raise RuntimeError('trial failed (exit %d): %s' % (completed.returncode,label))
                for result in parse_output(completed.stdout,task['shape']):
                    row={key:task[key] for key in ('trial','seed','iterations','order')}
                    row.update(result)
                    writer.writerow(row)
                    samples.append(row)
                stream.flush()
                manifest['completed_trials']=index
                save_json(manifest_path,manifest)
                print('Completed %d/%d: %s' % (index,len(tasks),label), flush=True)
        summary = summarize(samples)
        with (destination/'summary.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(summary[0]))
            writer.writeheader(); writer.writerows(summary)
        manifest.update(status='complete',end_utc=now())
        save_json(manifest_path,manifest)
        return summary
    except BaseException as error:
        manifest.update(status='failed',end_utc=now(),error=str(error))
        save_json(manifest_path,manifest)
        raise

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--trials',type=int,default=6)
    parser.add_argument('--shape-set',choices=('train','heldout'),default='train')
    parser.add_argument('--iterations',type=int,default=50)
    parser.add_argument('--shuffle-seed',type=int,default=20261129)
    args=parser.parse_args()
    run_suite(args.executable,args.output,args.trials,args.iterations,
              shapes=SHAPES if args.shape_set=='train' else HELDOUT_SHAPES,
              shuffle_seed=args.shuffle_seed,profile=args.shape_set)

if __name__=='__main__':
    main()
