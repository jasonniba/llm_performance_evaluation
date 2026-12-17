"""Tests locaux du pipeline SportSee, sans réseau ni index de production."""
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError
from utils import vector_store as vs
from utils.validation import validate_documents, validate_chunks, validate_embeddings


def document(text='Anthony Edwards plays basketball.'):
    return {'page_content': text, 'metadata': {
        'source': 'test.pdf', 'filename': 'test.pdf',
        'category': 'test', 'full_path': 'inputs/test.pdf'}}


def fake_embeddings(*, model, input):
    return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=[1.0] + [0.0] * (vs.EMBEDDING_DIM - 1)) for i in range(len(input))])


class ValidationTests(unittest.TestCase):
    def test_empty_document(self):
        with self.assertRaises(ValidationError):
            validate_documents([document('  ')])

    def test_invalid_metadata(self):
        doc = document()
        del doc['metadata']['source']
        with self.assertRaises(ValidationError):
            validate_documents([doc])

    def test_cleaning(self):
        result = validate_documents([document('NBA\r\nStats\x00')])
        self.assertEqual(result[0]['page_content'], 'NBA\nStats')

    def test_invalid_embeddings(self):
        for vectors in [np.zeros((1, 1024)), np.ones((1, 3)),
                        np.full((1, 1024), np.nan), np.full((1, 1024), np.inf)]:
            with self.subTest(shape=vectors.shape), self.assertRaises(ValueError):
                validate_embeddings(vectors, expected_count=1, expected_dim=1024)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.index_path = Path(directory.name) / 'test.idx'
        self.chunks_path = Path(directory.name) / 'test.pkl'
        for name, value in [('FAISS_INDEX_FILE', str(self.index_path)),
                            ('DOCUMENT_CHUNKS_FILE', str(self.chunks_path)),
                            ('MISTRAL_API_KEY', 'fake-test-key')]:
            patcher = patch.object(vs, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(vs, 'MistralClient')
        client_class = patcher.start()
        self.addCleanup(patcher.stop)
        self.client = client_class.return_value
        self.client.embeddings.side_effect = fake_embeddings
        self.store = vs.VectorStoreManager()

    def test_chunk_validation(self):
        chunks = self.store._split_documents_to_chunks([document()])
        self.assertTrue(chunks)
        with self.assertRaises(ValueError):
            validate_chunks(chunks + deepcopy(chunks), max_size=vs.CHUNK_SIZE)
        invalid = deepcopy(chunks)
        invalid[0]['text'] = 'x' * (vs.CHUNK_SIZE + 1)
        with self.assertRaises(ValueError):
            validate_chunks(invalid, max_size=vs.CHUNK_SIZE)

    def test_build_reload_search(self):
        self.store.build_index([document()])
        self.assertEqual(self.store.index.ntotal, len(self.store.document_chunks))
        reloaded = vs.VectorStoreManager()
        self.assertEqual(reloaded.index.ntotal, 1)
        results = reloaded.search('NBA?', k=5)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]['text'], document()['page_content'])
        self.assertAlmostEqual(results[0]['raw_score'], 1.0, places=5)

    def test_api_failure_preserves_index(self):
        self.store.build_index([document()])
        old_index = self.store.index
        old_chunks = deepcopy(self.store.document_chunks)
        old_files = [p.read_bytes() for p in (self.index_path, self.chunks_path)]
        self.client.embeddings.side_effect = RuntimeError('Simulated API failure')
        with self.assertRaises(RuntimeError):
            self.store.build_index([document('New document')])
        self.assertIs(self.store.index, old_index)
        self.assertEqual(self.store.document_chunks, old_chunks)
        self.assertEqual([p.read_bytes() for p in (self.index_path, self.chunks_path)], old_files)

    def test_invalid_embedding_response(self):
        self.client.embeddings.side_effect = None
        self.client.embeddings.return_value = SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0.0] * vs.EMBEDDING_DIM)])
        with self.assertRaises(ValueError):
            self.store.build_index([document()])
        self.assertFalse(self.index_path.exists())
        self.assertFalse(self.chunks_path.exists())

    def test_missing_embedding(self):
        self.client.embeddings.side_effect = None
        self.client.embeddings.return_value = SimpleNamespace(data=[])
        with self.assertRaises(ValueError):
            self.store.build_index([document()])
        self.assertFalse(self.index_path.exists())

    def test_empty_query(self):
        self.store.build_index([document()])
        self.client.embeddings.reset_mock()
        with self.assertRaises(ValueError):
            self.store.search('  ')
        self.client.embeddings.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
