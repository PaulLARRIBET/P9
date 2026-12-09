import json
import unittest
from pathlib import Path

from p9.evaluation import assess


class EvaluationTests(unittest.TestCase):
    def test_replays_pilot_and_compares_candidate_counts(self):
        directory = Path(__file__).resolve().parents[1] / 'evaluation'
        cases = json.loads((directory / 'cases.json').read_text())['cases']
        baseline = json.loads((directory / 'baseline.json').read_text())
        followup = json.loads((directory / 'followup.json').read_text())
        for report, correct, partial, incorrect in (
            (baseline, 3, 0, 3),
            (followup['k5'], 5, 1, 0),
            (followup['k3'], 6, 0, 0),
        ):
            with self.subTest(correct=correct):
                counts = assess(report, cases)['automatic_evaluation']['counts']
                self.assertEqual(counts, {
                    'correcte': correct, 'partiellement correcte': partial,
                    'incorrecte': incorrect,
                })
        new_cases = json.loads((directory / 'new_cases.json').read_text())['cases']
        self.assertEqual(assess(followup['new'], new_cases)['automatic_evaluation']['accuracy'], 1.0)
