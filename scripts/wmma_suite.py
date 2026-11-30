#!/usr/bin/env python3
"""Repeated, matched-precision WMMA/cuBLAS benchmark for allocated Tensor Core GPUs."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
from benchmark_suite import SHAPES, now, save_json, quantile

KERNELS=('wmma16','wmma_shared64','cublas_fp16_fp32')
# Frozen after job 3753, before any WMMA timings on these shapes.
HELDOUT_SHAPES=((96,80,48),(144,160,96),(320,320,320),(384,512,256),
                (512,384,384),(768,768,512),(896,640,768),(1023,1009,511),
                (128,2048,256),(2048,128,256),(64,512,2048),(256,256,1024))
HEADER=('kernel','m','n','k','padded_m','padded_n','padded_k','ms','useful_gflops',
        'padded_gflops','max_abs_error','input_quantization_max_abs','reference_quantization_max_abs','wmma_work_factor')
FIELDS=('trial','seed','iterations','order')+HEADER

def parse_output(text,shape,kernels=KERNELS):
    reader=csv.DictReader(io.StringIO(text))
    if tuple(reader.fieldnames or ())!=HEADER:raise ValueError('unexpected mixed-precision CSV header')
    rows=list(reader)
    if len(rows)!=len(kernels) or sorted(r['kernel'] for r in rows)!=sorted(kernels):
        raise ValueError('missing/duplicate WMMA or matched cuBLAS result')
    padded=tuple(((size+15)//16)*16 for size in shape)
    for row in rows:
        if tuple(int(row[k]) for k in ('m','n','k'))!=tuple(shape):raise ValueError('logical shape mismatch')
        if tuple(int(row[k]) for k in ('padded_m','padded_n','padded_k'))!=padded:raise ValueError('padded shape mismatch')
        for key in HEADER[7:-1]:
            row[key]=float(row[key])
            if not math.isfinite(row[key]) or row[key]<0:raise ValueError('invalid numeric result: '+key)
        if row['ms']<=0:raise ValueError('nonpositive timing')
        for key,work in (('useful_gflops',math.prod(shape)),('padded_gflops',math.prod(padded))):
            if not math.isclose(row[key],2*work/(row['ms']*1e6),rel_tol=1e-4):
                raise ValueError('throughput inconsistent with dimensions/timing')
        factor=row['wmma_work_factor']
        if row['kernel']=='cublas_fp16_fp32':
            if factor!='':raise ValueError('cuBLAS internal work must be reported as unknown')
            row['wmma_work_factor']=None
        else:
            factor=float(factor)
            scheduled=math.prod(((size+tile-1)//tile)*tile for size,tile in zip(padded,(64,64,32)))
            expected=scheduled/math.prod(padded) if row['kernel'] in ('wmma_shared64','wmma_vector64') else 1
            if not math.isfinite(factor) or not math.isclose(factor,expected,rel_tol=1e-7):
                raise ValueError('incorrect WMMA scheduled work factor')
            row['wmma_work_factor']=factor
    for key in ('input_quantization_max_abs','reference_quantization_max_abs'):
        if any(row[key]!=rows[0][key] for row in rows[1:]):raise ValueError('baselines did not report identical quantization metrics')
    return rows

def summarize(rows):
    groups={}
    for row in rows:
        key=tuple(int(row[x]) for x in ('m','n','k'))+(row['kernel'],)
        groups.setdefault(key,[]).append(row)
    result=[]
    for (m,n,k,kernel),samples in sorted(groups.items()):
        times=[float(r['ms']) for r in samples];median=statistics.median(times)
        mp,np,kp=tuple(((size+15)//16)*16 for size in (m,n,k))
        factor=samples[0]['wmma_work_factor']
        factor=None if factor in ('',None) else float(factor)
        result.append(dict(m=m,n=n,k=k,kernel=kernel,trials=len(samples),wmma_work_factor=factor,
            padded_m=mp,padded_n=np,padded_k=kp,padding_work_ratio=mp*np*kp/(m*n*k),
            median_ms=median,min_ms=min(times),p25_ms=quantile(times,.25),p75_ms=quantile(times,.75),max_ms=max(times),
            useful_gflops=2*m*n*k/(median*1e6),padded_gflops=2*mp*np*kp/(median*1e6),
            max_abs_error=max(float(r['max_abs_error']) for r in samples),
            input_quantization_max_abs=max(float(r['input_quantization_max_abs']) for r in samples),
            reference_quantization_max_abs=max(float(r['reference_quantization_max_abs']) for r in samples)))
    for row in result:
        baseline=next(r for r in result if (r['m'],r['n'],r['k'])==(row['m'],row['n'],row['k']) and r['kernel']=='cublas_fp16_fp32')
        row['fraction_of_cublas_throughput']=baseline['median_ms']/row['median_ms']
    return result

def run_suite(executable,destination,trials=6,iterations=50,shapes=SHAPES,timeout=120,kernels=KERNELS):
    if not 1<=trials<=100 or not 1<=iterations<=10000:raise ValueError('invalid trials/iterations')
    if not shapes or any(len(s)!=3 or any(not 1<=x<=4096 for x in s) for s in shapes):raise ValueError('invalid shapes')
    executable=Path(executable).resolve()
    if not executable.is_file():raise FileNotFoundError(executable)
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    raw=destination/'raw';raw.mkdir()
    tasks=[dict(shape=list(s),trial=trial,seed=2000+trial,order=(trial-1)%len(kernels)+1) for s in shapes for trial in range(1,trials+1)]
    random.Random(20261129).shuffle(tasks)
    manifest=dict(schema_version=2,status='running',start_utc=now(),completed_trials=0,tasks=tasks,kernels=kernels,
        shape_profile='wmma-heldout-v1' if tuple(shapes)==HELDOUT_SHAPES else 'training-or-custom',
        frozen_policy='mixed-shape-v1: shared64 iff M>=128 and N>=128 and K>=256 and M*N>=262144; otherwise direct wmma16',
        executable=str(executable),executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),
        iterations=iterations,shuffle_seed=20261129,
        precision='FP16 inputs, FP32 accumulation/output; matched ceil16 padded dimensions',
        work_accounting='padded_gflops is padded-problem work; wmma_work_factor tracks extra custom WMMA tiles; cuBLAS internal work unknown',
        reference='double accumulation of FP16-roundtripped inputs',
        validation_atol=5e-4,validation_rtol=3e-3,
        timing='CUDA events; padding, conversion, transfer and CPU reference excluded')
    save_json(destination/'manifest.json',manifest)
    samples=[]
    try:
        with (destination/'trials.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader();stream.flush()
            for index,task in enumerate(tasks,1):
                command=[str(executable),*map(str,task['shape']),'--seed',str(task['seed']),
                         '--order',str(task['order']),'--iterations',str(iterations)]
                label='%03d_%s_trial%d'%(index,'x'.join(map(str,task['shape'])),task['trial'])
                try:completed=subprocess.run(command,text=True,capture_output=True,timeout=timeout)
                except subprocess.TimeoutExpired as error:
                    for suffix,value in (('stdout.csv',error.stdout),('stderr.log',error.stderr)):
                        if isinstance(value,bytes):value=value.decode(errors='replace')
                        (raw/(label+'.'+suffix)).write_text(value or '')
                    raise RuntimeError('trial timed out: '+label) from error
                (raw/(label+'.stdout.csv')).write_text(completed.stdout)
                (raw/(label+'.stderr.log')).write_text(completed.stderr)
                save_json(raw/(label+'.json'),dict(command=command,returncode=completed.returncode))
                if completed.returncode:raise RuntimeError('trial failed (exit %d): %s'%(completed.returncode,label))
                for result in parse_output(completed.stdout,task['shape'],kernels):
                    row=dict(trial=task['trial'],seed=task['seed'],iterations=iterations,order=task['order']);row.update(result)
                    writer.writerow(row);samples.append(row)
                stream.flush();manifest['completed_trials']=index;save_json(destination/'manifest.json',manifest)
                print('Completed WMMA %d/%d: %s'%(index,len(tasks),label),flush=True)
        result=summarize(samples)
        with (destination/'summary.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
        manifest.update(status='complete',end_utc=now());save_json(destination/'manifest.json',manifest)
        return result
    except BaseException as error:
        manifest.update(status='failed',end_utc=now(),error=str(error));save_json(destination/'manifest.json',manifest)
        raise

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--trials',type=int,default=6);parser.add_argument('--iterations',type=int,default=50)
    parser.add_argument('--profile',choices=('training','heldout'),default='training')
    args=parser.parse_args();run_suite(args.executable,args.output,args.trials,args.iterations,
                                      shapes=HELDOUT_SHAPES if args.profile=='heldout' else SHAPES)
if __name__=='__main__':main()
