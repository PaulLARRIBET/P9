import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from p9.rag import EventRAG


class RetrievalTests(unittest.TestCase):
    def test_explicit_date_uses_occurrences_and_formats_catalogue_facts(self):
        rag = EventRAG(Mock(), FakeListChatModel(responses=['{"fiches":[1]}']))
        rag.retrieve = Mock(return_value=[{
            'text': 'Freedom Jazz Dance\nUn concert.',
            'metadata': {
                'uid': 'jazz', 'title': 'Freedom Jazz Dance', 'venue': 'Grand Parc',
                'conditions': 'gratuit sans réservation',
                'timings': '[{"begin":"2026-12-18T19:30:00Z","end":"2026-12-18T22:30:00Z"}]',
            },
        }])
        now = datetime(2026, 12, 4, tzinfo=timezone.utc)
        answer = rag.ask('Du jazz le 18 décembre 2026 ?', now=now)
        self.assertIn('18 décembre 2026 à 20:30', answer['answer'])
        self.assertIn('gratuit sans réservation', answer['answer'])
        self.assertEqual(answer['sources'][0]['uid'], 'jazz')

        answer = rag.ask('Freedom Jazz Dance le 19 décembre 2026 ?', now=now)
        self.assertIn('Aucune occurrence', answer['answer'])
        self.assertIn('18 décembre 2026 à 20:30', answer['answer'])

    def test_refusal_exposes_no_candidate_sources(self):
        rag = EventRAG(Mock(), FakeListChatModel(responses=['{"fiches":[]}']))
        rag.retrieve = Mock(return_value=[{
            'text': 'Un concert',
            'metadata': {'uid': 'jazz', 'title': 'Concert jazz'},
        }])
        self.assertFalse(rag.ask('Quel est le cours de l’euro ?')['sources'])

    def test_filter_dates_and_deduplicate(self):
        store = Mock()
        store.index = SimpleNamespace(ntotal=10)
        def search(question, **kwargs):
            candidates = [Document(page_content='Jazz', metadata={'uid': uid, 'end_date': end})
                for uid, end in [('old', '2020-01-01T00:00:00Z'), ('new', '2030-01-01T00:00:00Z'),
                                 ('new', '2030-01-01T00:00:00Z'), ('bad', 'invalide')]]
            return [(d, 0.1) for d in candidates if kwargs['filter'](d.metadata)]
        store.similarity_search_with_score.side_effect = search
        results = EventRAG(store).retrieve('Jazz', now=datetime(2026, 11, 5, tzinfo=timezone.utc))
        self.assertEqual([r['metadata']['uid'] for r in results], ['new'])

    def test_no_results_does_not_call_llm(self):
        store, chat = Mock(), Mock()
        store.index = SimpleNamespace(ntotal=0)
        store.similarity_search_with_score.return_value = []
        self.assertEqual(EventRAG(store, chat).ask('Jazz')['sources'], [])
        chat.invoke.assert_not_called()

    def test_empty_question(self):
        with self.assertRaises(ValueError):
            EventRAG(Mock()).retrieve('   ')
