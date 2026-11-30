"""WMMA benchmark parser/aggregation tests; no CUDA execution."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

repo=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(repo/'scripts'))
spec=importlib.util.spec_from_file_location('wmma_suite',repo/'scripts/wmma_suite.py')
suite=importlib.util.module_from_spec(spec);spec.loader.exec_module(suite)

class WmmaSuiteTests(unittest.TestCase):
    def test_fresh_profile(self):
        self.assertEqual(len(suite.HELDOUT_SHAPES),12)
        self.assertEqual(len(set(suite.HELDOUT_SHAPES)),12)
        self.assertFalse(set(suite.HELDOUT_SHAPES)&set(suite.SHAPES))

    def executable(self,root,fail=False):
        path=root/'fake-wmma'
        path.write_text('''#!/usr/bin/env python3
import sys
m,n,k=map(int,sys.argv[1:4]);mp,np,kp=[((x+15)//16)*16 for x in (m,n,k)]
seed=int(sys.argv[sys.argv.index('--seed')+1]);order=int(sys.argv[sys.argv.index('--order')+1])
'''+("if seed==2002: print('intentional WMMA fixture failure',file=sys.stderr);sys.exit(7)\n" if fail else '')+'''
names=['wmma16','wmma_shared64','cublas_fp16_fp32']
print('kernel,m,n,k,padded_m,padded_n,padded_k,ms,useful_gflops,padded_gflops,max_abs_error,input_quantization_max_abs,reference_quantization_max_abs,wmma_work_factor')
for position in range(3):
    index=(position+order-1)%3;ms=(index+1)*(seed-2000)
    factor='' if index==2 else (str((((mp+63)//64)*64)*(((np+63)//64)*64)*(((kp+31)//32)*32)/(mp*np*kp)) if index==1 else '1')
    print('%s,%d,%d,%d,%d,%d,%d,%g,%.9g,%.9g,0.00001,0.0001,0.002,%s'%(names[index],m,n,k,mp,np,kp,ms,2*m*n*k/(ms*1e6),2*mp*np*kp/(ms*1e6),factor))
''');path.chmod(0o755);return path

    def test_trials_padding_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output=root/'measurements'
            result=suite.run_suite(self.executable(root),output,trials=2,iterations=7,shapes=((2,3,4),(17,19,33)))
            manifest=json.loads((output/'manifest.json').read_text())
            self.assertEqual(manifest['status'],'complete');self.assertEqual(manifest['completed_trials'],4)
            self.assertEqual(len(result),6)
            with (output/'trials.csv').open() as stream:self.assertEqual(len(list(csv.DictReader(stream))),12)
            for row in result:
                base=suite.KERNELS.index(row['kernel'])+1
                self.assertEqual(row['median_ms'],1.5*base)
                self.assertEqual(row['padding_work_ratio'],row['padded_m']*row['padded_n']*row['padded_k']/(row['m']*row['n']*row['k']))
                self.assertEqual(row['reference_quantization_max_abs'],.002)
            with self.assertRaises(FileExistsError):suite.run_suite(root/'fake-wmma',output,trials=1,shapes=((2,3,4),))

    def test_failure_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output=root/'measurements'
            with self.assertRaises(RuntimeError):suite.run_suite(self.executable(root,fail=True),output,trials=2,shapes=((2,3,4),))
            manifest=json.loads((output/'manifest.json').read_text())
            self.assertEqual(manifest['status'],'failed');self.assertIn('exit 7',manifest['error'])
            self.assertFalse((output/'summary.csv').exists())
            self.assertTrue(any('intentional WMMA fixture failure' in p.read_text() for p in (output/'raw').glob('*.stderr.log')))

    def test_vector_candidate_parser(self):
        kernels=('wmma16','wmma_shared64','wmma_vector64','cublas_fp16_fp32')
        header=','.join(suite.HEADER)+'\n'
        factors=('1','32','32','')
        text=header+''.join('%s,2,3,4,16,16,16,1,0.000048,0.008192,0,0.0001,0.002,%s\n'%(name,factor) for name,factor in zip(kernels,factors))
        self.assertEqual(len(suite.parse_output(text,(2,3,4),kernels)),4)
        with self.assertRaises(ValueError):suite.parse_output(text,(2,3,4))

    def test_reject_bad_metadata(self):
        header=','.join(suite.HEADER)+'\n'
        valid=header+''.join('%s,2,3,4,16,16,16,1,0.000048,0.008192,0,0.0001,0.002,%s\n'%(name,{'wmma16':'1','wmma_shared64':'32','cublas_fp16_fp32':''}[name]) for name in suite.KERNELS)
        self.assertEqual(len(suite.parse_output(valid,(2,3,4))),3)
        bad=[valid.replace(',16,16,16,',',16,16,32,'),valid.replace(',1,0.000048',',nan,0.000048'),
             valid.replace('0.008192','99'),valid.replace('cublas_fp16_fp32','wmma16'),valid.replace('0.002,32','0.002,1')]
        lines=valid.splitlines();lines[-1]=lines[-1].replace('0.0001','0.0002');bad.append('\n'.join(lines)+'\n')
        for output in bad:
            with self.assertRaises(ValueError):suite.parse_output(output,(2,3,4))

if __name__=='__main__':unittest.main()
