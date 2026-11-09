"""Parallel aggregation preserves independent identities and failed searches."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

path=Path(__file__).resolve().parents[1]/'validation/hyperboloidal/measure_binary_horizons.py'
spec=importlib.util.spec_from_file_location('parallel_horizons',path)
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)


class ParallelHorizonTests(unittest.TestCase):
    def fixture(self,root):
        records=[]
        for i in (0,1):
            output=root/'workers'/f'hole-{i}';output.mkdir(parents=True)
            report=dict(archive_sha256='same',source_sha256={'source':'same'},source_changes={},
                native_seed_library_sha256='same',finder_provenance={'library_sha256':'same'},
                horizons=[dict(hole_index=i,found=True,complete_surface=True,mass=.4+i*.2)])
            (output/'horizons.json').write_text(json.dumps(report))
            (output/f'hole-{i}.last_trial.json').write_text(json.dumps({'hole':i}))
            records.append(dict(hole=i,returncode=0,output=str(output)))
        return argparse.Namespace(output=root,workers=2),records

    def test_distinct_holes_and_parent_trial_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            args,records=self.fixture(Path(folder))
            r=driver.combine_workers(args,records,2.)
            self.assertTrue(r['valid'])
            self.assertEqual([x['mass'] for x in r['horizons']],[.4,.6000000000000001])
            for i in (0,1):self.assertEqual(json.loads((args.output/f'hole-{i}.last_trial.json').read_text()),{'hole':i})

    def test_crashed_worker_keeps_other_hole_but_invalidates_pair(self):
        with tempfile.TemporaryDirectory() as folder:
            args,records=self.fixture(Path(folder));records[1]['returncode']=1
            r=driver.combine_workers(args,records,2.)
            self.assertFalse(r['valid']);self.assertEqual(len(r['horizons']),1)
            self.assertEqual(len(r['worker_failures']),1)

    def test_mismatched_geometry_and_duplicate_hole_are_rejected(self):
        for key in ('archive_sha256','hole_index'):
            with self.subTest(key=key),tempfile.TemporaryDirectory() as folder:
                args,records=self.fixture(Path(folder));path=Path(records[1]['output'])/'horizons.json'
                r=json.loads(path.read_text())
                if key=='hole_index':r['horizons'][0][key]=0
                else:r[key]='different'
                path.write_text(json.dumps(r))
                with self.assertRaises(ValueError):driver.combine_workers(args,records,2.)


if __name__=='__main__':unittest.main()
