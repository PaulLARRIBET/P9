import tempfile
import unittest
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS
from p9.indexing import prepare_chunks, build_index


class LocalEmbeddings(Embeddings):
    """Vecteurs déterministes pour tester FAISS sans appel réseau."""
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [float('jazz' in text.lower()), float('danse' in text.lower()), 0.1]


class IndexingTests(unittest.TestCase):
    def setUp(self):
        self.events = [dict(uid='1', title='Jazz', description='Concert jazz', city='Bordeaux'),
                       dict(uid='2', title='Danse', description='Atelier danse', city='Bordeaux')]

    def test_chunk_coverage_and_metadata(self):
        self.events[0]['description'] = 'Musique et jazz. ' * 100
        chunks = prepare_chunks(self.events, 120, 20)
        self.assertEqual({c.metadata['uid'] for c in chunks}, {'1', '2'})
        self.assertTrue(all(len(c.page_content) <= 120 for c in chunks))
        self.assertEqual(len({c.metadata['chunk_id'] for c in chunks}), len(chunks))
        self.assertTrue(all(c.metadata['city'] == 'Bordeaux' for c in chunks))

    def test_index_persistence_and_retrieval(self):
        chunks = prepare_chunks(self.events)
        embeddings = LocalEmbeddings()
        index = build_index(chunks, embeddings, batch_size=1)
        self.assertEqual(index.index.ntotal, len(chunks))
        with tempfile.TemporaryDirectory() as directory:
            index.save_local(directory)
            restored = FAISS.load_local(directory, embeddings,
                allow_dangerous_deserialization=True, normalize_L2=True)
            self.assertEqual(restored.similarity_search('jazz', k=1)[0].metadata['uid'], '1')

    def test_invalid_corpus(self):
        with self.assertRaises(ValueError):
            prepare_chunks([])
        with self.assertRaises(ValueError):
            prepare_chunks(self.events * 2)
        with self.assertRaises(ValueError):
            prepare_chunks(self.events, 100, 100)


if __name__ == '__main__':
    unittest.main()
