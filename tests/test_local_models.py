import unittest
from unittest.mock import patch
from langchain_huggingface import HuggingFaceEmbeddings
from p9.local_models import E5Embeddings


class EmbeddingTests(unittest.TestCase):
    def test_e5_prefixes_without_model_download(self):
        embeddings = E5Embeddings.model_construct()
        with patch.object(HuggingFaceEmbeddings, 'embed_documents', return_value=[[1.0, 0.0]]) as encode:
            self.assertEqual(embeddings.embed_documents(['Concert jazz']), [[1.0, 0.0]])
            encode.assert_called_once_with(['passage: Concert jazz'])
            encode.reset_mock()
            self.assertEqual(embeddings.embed_query('Que voir ?'), [1.0, 0.0])
            encode.assert_called_once_with(['query: Que voir ?'])
