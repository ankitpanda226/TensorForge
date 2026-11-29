"""Benchmark orchestration tests; uses a temporary fake executable, never a GPU."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

repo=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('benchmark_suite',repo/'scripts/benchmark_suite.py')
suite=importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)

class SuiteTests(unittest.TestCase):
    def executable(self,root,fail=False):
        path=root/'fake-gpu'
        path.write_text('''#!/usr/bin/env python3
import sys
m,n,k=map(int,sys.argv[1:4])
seed=int(sys.argv[sys.argv.index('--seed')+1])
order=int(sys.argv[sys.argv.index('--order')+1])
'''+("if seed==1002: print('intentional test failure',file=sys.stderr);sys.exit(7)\n" if fail else '')+'''
names=['naive','tiled16','tiled32','register64','cublas','auto']
print('kernel,m,n,k,ms,gflops,max_abs_error,implementation')
for i in range(6):
    name=names[(i+order-1)%6]
    ms=(names.index(name)+1)*float(seed-1000)
    implementation='naive' if name=='auto' else name
    print('%s,%d,%d,%d,%.9g,%.9g,0,%s' % (name,m,n,k,ms,2*m*n*k/(ms*1e6),implementation))
''')
        path.chmod(0o755)
        return path

    def test_complete_trials_and_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output=root/'measurements'
            summary=suite.run_suite(self.executable(root),output,trials=3,iterations=7,
                                    shapes=((2,3,4),(5,2,7)),shuffle_seed=1)
            manifest=json.loads((output/'manifest.json').read_text())
            self.assertEqual(manifest['status'],'complete')
            self.assertEqual(manifest['completed_trials'],6)
            self.assertEqual(len(summary),12)
            with (output/'trials.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))),36)
            for row in summary:
                base=suite.KERNELS.index(row['kernel'])+1
                self.assertEqual(row['trials'],3)
                self.assertEqual(row['median_ms'],2*base)
                self.assertEqual(row['p25_ms'],1.5*base)
                self.assertEqual(row['p75_ms'],2.5*base)
                if row['kernel']=='auto':
                    self.assertEqual(row['implementation'],'naive')
                    self.assertEqual(row['regret_vs_best_custom'],6)
            with self.assertRaises(FileExistsError):
                suite.run_suite(root/'fake-gpu',output,trials=1,shapes=((2,3,4),))

    def test_failure_retained_without_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output=root/'measurements'
            with self.assertRaises(RuntimeError):
                suite.run_suite(self.executable(root,fail=True),output,trials=3,
                                shapes=((2,3,4),),shuffle_seed=0)
            manifest=json.loads((output/'manifest.json').read_text())
            self.assertEqual(manifest['status'],'failed')
            self.assertIn('exit 7',manifest['error'])
            self.assertFalse((output/'summary.csv').exists())
            self.assertTrue(any('intentional test failure' in p.read_text()
                                for p in (output/'raw').glob('*.stderr.log')))

    def test_reject_corrupt_results(self):
        valid='kernel,m,n,k,ms,gflops,max_abs_error,implementation\n'+''.join(
            '%s,2,3,4,1,0.000048,0,%s\n'%(name,'naive' if name=='auto' else name) for name in suite.KERNELS)
        self.assertEqual(len(suite.parse_output(valid,(2,3,4))),len(suite.KERNELS))
        for output in (valid.replace('1,0.000048','nan,0.000048'),
                       valid.replace('0.000048','99'),valid.replace('cublas','naive'),
                       valid.replace(',2,3,4,',',2,3,5,'),valid.replace(',1,0.000048',',0,0.000048'),
                       valid.replace('0,cublas\n','0,auto\n')):
            with self.assertRaises(ValueError):suite.parse_output(output,(2,3,4))

    def test_holdout_split(self):
        self.assertTrue(set(suite.SHAPES).isdisjoint(suite.HELDOUT_SHAPES))
        self.assertEqual(len(suite.HELDOUT_SHAPES),10)

if __name__=='__main__':unittest.main()
