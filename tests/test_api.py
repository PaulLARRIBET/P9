import unittest
from unittest.mock import Mock
import httpx
from fastapi.testclient import TestClient
from p9.api import create_app


class APITests(unittest.TestCase):
    def test_ask_and_validation_and_single_load(self):
        rag = Mock()
        rag.ask.return_value = {'answer': 'Un concert [1]', 'sources': [{'reference': 1}]}
        loader = Mock(return_value=rag)
        with TestClient(create_app(loader=loader)) as client:
            self.assertEqual(client.get('/health').status_code, 200)
            response = client.post('/ask', json={'question': ' Jazz ? '})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['sources'][0]['reference'], 1)
            rag.ask.assert_called_once_with('Jazz ?', 5)
            for body in [{}, {'question': '  '}, {'question': 'Jazz', 'k': 11}]:
                self.assertEqual(client.post('/ask', json=body).status_code, 422)
            self.assertIn('/ask', client.get('/openapi.json').json()['paths'])
        loader.assert_called_once()

    def test_ollama_unavailable(self):
        rag = Mock()
        rag.ask.side_effect = httpx.ConnectError('refused')
        with TestClient(create_app(loader=Mock(return_value=rag))) as client:
            self.assertEqual(client.post('/ask', json={'question': 'Jazz'}).status_code, 503)

    def test_rebuild_and_reload(self):
        old, new = Mock(), Mock()
        old.manifest = {
            'created_at': '2026-12-01T10:00:00Z', 'events': 10, 'vectors': 20,
            'dimensions': 384, 'embedding_model': 'e5', 'source_sha256': 'corpus',
            'source': '/private/path',
        }
        new.manifest = dict(old.manifest, events=11, vectors=23)
        new.ask.return_value = {'answer': 'Nouvel index', 'sources': []}
        loader = Mock(side_effect=[old, new])
        builder = Mock()
        with TestClient(create_app(loader=loader, builder=builder)) as client:
            self.assertEqual(client.get('/metadata').json()['vectors'], 20)
            self.assertEqual(client.post('/rebuild').status_code, 200)
            metadata = client.get('/metadata').json()
            self.assertEqual(metadata['vectors'], 23)
            self.assertEqual(metadata['corpus_sha256'], 'corpus')
            self.assertNotIn('source', metadata)
            self.assertEqual(client.post('/ask', json={'question': 'Jazz'}).json()['answer'], 'Nouvel index')
        builder.assert_called_once()
        self.assertEqual(loader.call_count, 2)

    def test_missing_index(self):
        with self.assertLogs('p9.api', level='ERROR'):
            with TestClient(create_app(loader=Mock(side_effect=FileNotFoundError()))) as client:
                self.assertEqual(client.get('/health').status_code, 503)
                self.assertEqual(client.get('/metadata').status_code, 503)
                self.assertEqual(client.post('/ask', json={'question': 'Jazz'}).status_code, 503)

    def test_failed_rebuild_preserves_service(self):
        rag = Mock()
        rag.ask.return_value = {'answer': 'Ancien index', 'sources': []}
        with TestClient(create_app(loader=Mock(return_value=rag), builder=Mock(side_effect=RuntimeError()))) as client:
            with self.assertLogs('p9.api', level='ERROR'):
                self.assertEqual(client.post('/rebuild').status_code, 500)
            self.assertEqual(client.post('/ask', json={'question': 'Jazz'}).status_code, 200)
