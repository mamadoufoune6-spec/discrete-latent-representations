"""Validate published scientific records without downloading data or models."""
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
METRICS=ROOT/'experiments/metrics'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


class RecordedResultsTests(unittest.TestCase):
    def test_comparison_matches_saved_model_records(self):
        with (METRICS/'comparison.csv').open(newline='',encoding='utf-8') as handle:
            table={row['name']:row for row in csv.DictReader(handle)}
        expected={}
        for path in METRICS.glob('*/summary.json'):
            data=load(path)
            if 'config' in data:
                expected[path.parent.name]=(data['selected']['validation'],data['nominal_bits_per_token'])
        self.assertEqual(len(expected),19)
        for data in load(METRICS/'historical_baselines/summary.json')['results']:
            name='VQ-1' if data['stages']==1 else 'RVQ-'+str(data['stages'])
            expected[name]=(data['selected']['validation'],data['nominal_bits_per_token'])
        self.assertEqual(set(table),set(expected))
        for name,(metrics,bits) in expected.items():
            self.assertAlmostEqual(float(table[name]['ce']),metrics['reconstruction_ce'],places=12)
            self.assertAlmostEqual(float(table[name]['accuracy']),metrics['accuracy'],places=12)
            self.assertEqual(float(table[name]['bits']),bits)

    def test_ragged_assignment_accounting_and_nominal_rate(self):
        for path in METRICS.glob('*/summary.json'):
            data=load(path)
            if 'config' not in data:
                continue
            config=data['config']
            bits=sum(config['scales'])/128*math.ceil(math.log2(config['codebook_size']))
            self.assertEqual(bits,data['nominal_bits_per_token'])
            for epoch in data['history']:
                for split in ('train','validation'):
                    m=epoch[split]
                    self.assertEqual(sum(g['tokens'] for g in m['frequency_groups'].values()),m['tokens'])
                    for scale,stage in zip(config['scales'],m['stages']):
                        self.assertEqual(sum(stage['assignment_counts']),scale*m['sequences'])
                        self.assertEqual(stage['active_codes']+stage['unused_codes'],config['codebook_size'])

    def test_final_test_after_frozen_selection(self):
        events=[json.loads(line) for line in (METRICS/'events.jsonl').read_text().splitlines()]
        frozen=next(e for e in events if e['event']=='final_selection_frozen')
        tests=[e for e in events if e['event']=='checkpoint_evaluated' and e.get('split')=='test']
        self.assertEqual(len(tests),2)
        self.assertTrue(all(datetime.fromisoformat(e['utc'])>datetime.fromisoformat(frozen['utc']) for e in tests))
        self.assertTrue(all(e['code_only_disagreements']==0 for e in tests))
