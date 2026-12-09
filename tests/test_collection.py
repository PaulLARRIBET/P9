import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from p9.collection import EXPORT_URL, PARIS, collect, fetch_events


class CollectionTests(unittest.TestCase):
    @patch('p9.collection.requests.get')
    def test_collection_writes_filtered_and_cleaned_corpus(self, get):
        recent = {
            'uid': '42', 'location_city': 'Bordeaux', 'title_fr': '<b>Jazz</b>',
            'longdescription_fr': '<p>Concert &amp; danse</p><script>hidden</script>',
            'firstdate_begin': '2026-02-28T15:00:00+01:00',
            'lastdate_end': '2026-02-28T17:00:00+01:00', 'updatedat': '2026-01-01',
        }
        get.return_value.json.return_value = [
            dict(recent, updatedat='2025-01-01', title_fr='Ancien titre'),
            recent,
            dict(recent, location_city='Paris'),
            dict(recent, lastdate_end='invalide'),
            dict(recent, firstdate_begin='2025-02-26T17:00:00+01:00',
                 lastdate_end='2025-02-27T23:59:00+01:00'),
            dict(recent, uid=''),
        ]
        reference = datetime(2026, 2, 28, 12, tzinfo=PARIS)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = collect(root, reference)
            cleaned = json.loads((root / 'data/processed/evenements_bordeaux.json').read_text())
            self.assertEqual(len(json.loads((root / 'data/raw/evenements_bordeaux.json').read_text())), 6)
            self.assertEqual(json.loads((root / 'data/processed/collection_report.json').read_text()), report)
        get.assert_called_once_with(EXPORT_URL, params=report['query'], timeout=180)
        get.return_value.raise_for_status.assert_called_once()
        self.assertIn('2025-02-28T00:00:00+01:00', report['query']['where'])
        self.assertEqual(report['quality_counts'], {
            'sans_lien_source': 1, 'hors_bordeaux': 1, 'dates_invalides': 1,
            'trop_anciens': 1, 'identifiant_titre_ou_description_manquant': 1, 'doublons_uid': 1,
        })
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0]['text'], 'Jazz\nConcert & danse')
        self.assertTrue(cleaned[0]['is_upcoming_at_collection'])

    @patch('p9.collection.requests.get')
    def test_rejects_an_export_with_wrong_shape(self, get):
        get.return_value.json.return_value = {'error': 'export'}
        with self.assertRaises(ValueError):
            fetch_events({})
