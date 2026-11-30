#!/usr/bin/env python3
from pathlib import Path
import argparse
from wmma_suite import run_suite
KERNELS=('wmma16','wmma_shared64','wmma_vector64','cublas_fp16_fp32')
# Experiment shapes, not a new held-out selector study. Existing policy stays frozen.
SHAPES=((65,63,17),(127,129,33),(256,256,256),(384,512,256),
        (768,768,512),(1024,1024,1024),(128,2048,256),(2048,128,256))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--executable',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run_suite(a.executable,a.output,trials=8,iterations=50,shapes=SHAPES,kernels=KERNELS)
