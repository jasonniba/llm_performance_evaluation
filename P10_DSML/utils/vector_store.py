"""Indexation et recherche FAISS avec validation des données SportSee."""
import logging
import math
import os
import pickle
import shutil
import tempfile
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from mistralai.client import MistralClient

from .config import (
    MISTRAL_API_KEY, EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE,
    FAISS_INDEX_FILE, DOCUMENT_CHUNKS_FILE, CHUNK_SIZE, CHUNK_OVERLAP,
)
from .validation import validate_documents, validate_chunks, validate_embeddings

logger = logging.getLogger(__name__)
EMBEDDING_DIM = 1024  # Dimension de mistral-embed, vérifiée par notre audit.


class VectorStoreManager:
    """Construit, charge et interroge un index de similarité cosinus."""

    def __init__(self):
        self.index: Optional[faiss.Index] = None
        self.document_chunks: list[dict] = []
        self.mistral_client = MistralClient(api_key=MISTRAL_API_KEY)
        self._load_index_and_chunks()

    def _load_index_and_chunks(self):
        index_path = Path(FAISS_INDEX_FILE)
        chunks_path = Path(DOCUMENT_CHUNKS_FILE)
        if not index_path.exists() and not chunks_path.exists():
            logger.warning("Aucun index existant.")
            return
        if not index_path.is_file() or not chunks_path.is_file():
            logger.error("Index incomplet : un fichier manque.")
            return
        try:
            index = faiss.read_index(str(index_path))
            # Uniquement les fichiers pickle locaux de confiance du projet.
            with chunks_path.open("rb") as file:
                chunks = validate_chunks(pickle.load(file), max_size=CHUNK_SIZE)
            if index.ntotal != len(chunks) or index.d != EMBEDDING_DIM:
                raise ValueError("Nombre de vecteurs ou dimension incohérents.")
            if index.metric_type != faiss.METRIC_INNER_PRODUCT:
                raise ValueError("L'index doit utiliser le produit scalaire.")
            validate_embeddings(index.reconstruct_n(0, index.ntotal),
                                expected_count=len(chunks), expected_dim=EMBEDDING_DIM)
            self.index, self.document_chunks = index, chunks
            logger.info("Index validé : %s vecteurs et %s chunks.", index.ntotal, len(chunks))
        except Exception:
            logger.exception("Chargement impossible : les fichiers existants sont conservés.")

    def _split_documents_to_chunks(self, documents: list[dict]) -> list[dict]:
        if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
            raise ValueError("CHUNK_OVERLAP doit être inférieur à CHUNK_SIZE.")
        documents = validate_documents(documents)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
            length_function=len, add_start_index=True,
        )
        all_chunks = []
        for doc_id, doc in enumerate(documents):
            source = Document(page_content=doc["page_content"], metadata=doc["metadata"])
            for i, chunk in enumerate(splitter.split_documents([source])):
                all_chunks.append({
                    "id": f"{doc_id}_{i}",
                    "text": chunk.page_content,
                    "metadata": {
                        **chunk.metadata,
                        "chunk_id_in_doc": i,
                        "start_index": chunk.metadata.get("start_index", -1),
                    },
                })
        chunks = validate_chunks(all_chunks, max_size=CHUNK_SIZE)
        logger.info("%s documents et %s chunks validés.", len(documents), len(chunks))
        return chunks

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        if not MISTRAL_API_KEY:
            raise RuntimeError("Clé API Mistral manquante.")
        response = self.mistral_client.embeddings(model=EMBEDDING_MODEL, input=texts)
        # Vérifier la correspondance entre l'ordre des textes et des vecteurs.
        data = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in data] != list(range(len(texts))):
            raise ValueError("Indices des embeddings manquants ou dupliqués.")
        return validate_embeddings([item.embedding for item in data],
                                   expected_count=len(texts), expected_dim=EMBEDDING_DIM)

    def _generate_embeddings(self, chunks: list[dict]) -> np.ndarray:
        chunks = validate_chunks(chunks, max_size=CHUNK_SIZE)
        if EMBEDDING_BATCH_SIZE < 1:
            raise ValueError("Taille de lot invalide.")
        batches = []
        for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
            texts = [chunk["text"] for chunk in chunks[start:start + EMBEDDING_BATCH_SIZE]]
            logger.info("Génération du lot %s.", start // EMBEDDING_BATCH_SIZE + 1)
            # Une exception interrompt la construction : aucun vecteur fictif.
            batches.append(self._embed_texts(texts))
        return validate_embeddings(np.concatenate(batches, axis=0),
                                   expected_count=len(chunks), expected_dim=EMBEDDING_DIM)

    def build_index(self, documents: list[dict]):
        """Ne remplace l'état courant qu'après validation et sauvegarde."""
        chunks = self._split_documents_to_chunks(documents)
        embeddings = self._generate_embeddings(chunks)
        faiss.normalize_L2(embeddings)
        validate_embeddings(embeddings, expected_count=len(chunks), expected_dim=EMBEDDING_DIM)
        index = faiss.IndexFlatIP(EMBEDDING_DIM)
        index.add(embeddings)
        if index.ntotal != len(chunks):
            raise RuntimeError("Index et chunks désynchronisés.")
        self._save_index_and_chunks(index, chunks)
        self.index, self.document_chunks = index, chunks
        logger.info("Nouvel index sauvegardé : %s vecteurs.", index.ntotal)

    def _save_index_and_chunks(self, index=None, chunks=None):
        """Prépare les deux fichiers avant remplacement, avec restauration sur erreur.

        À exécuter hors accès concurrent. Deux fichiers ne constituent pas une
        transaction atomique en cas d'arrêt brutal du processus.
        """
        index = self.index if index is None else index
        chunks = self.document_chunks if chunks is None else chunks
        if index is None or index.ntotal != len(chunks) or not chunks:
            raise ValueError("Index ou chunks invalides.")
        targets = [Path(FAISS_INDEX_FILE), Path(DOCUMENT_CHUNKS_FILE)]
        staged, backups, replaced = {}, {}, []
        try:
            for target in targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                    staged[target] = Path(tmp.name)
                if target.exists():
                    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                        backups[target] = Path(tmp.name)
                    shutil.copy2(target, backups[target])
            faiss.write_index(index, str(staged[targets[0]]))
            with staged[targets[1]].open("wb") as file:
                pickle.dump(chunks, file, protocol=pickle.HIGHEST_PROTOCOL)
            for target in targets:
                os.replace(staged[target], target)
                replaced.append(target)
        except Exception:
            for target in reversed(replaced):
                try:
                    if target in backups:
                        os.replace(backups[target], target)
                    else:
                        target.unlink(missing_ok=True)
                except OSError:
                    logger.exception("Restauration impossible pour %s. Sauvegarde : %s",
                                     target, backups.get(target))
                    # Conserver la sauvegarde pour restauration manuelle.
                    backups.pop(target, None)
            raise
        finally:
            for path in [*staged.values(), *backups.values()]:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Impossible de nettoyer %s", path)

    def search(self, query_text: str, k: int = 5, min_score: float | None = None) -> list[dict]:
        """Conserve le format des résultats attendu par le chatbot et RAGAS."""
        if self.index is None or not self.document_chunks:
            raise RuntimeError("Index FAISS indisponible.")
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("La question ne doit pas être vide.")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("Top K doit être un entier positif.")
        if min_score is not None and (not math.isfinite(min_score) or not 0 <= min_score <= 1):
            raise ValueError("min_score doit être compris entre 0 et 1.")
        query_embedding = self._embed_texts([query_text])
        faiss.normalize_L2(query_embedding)
        search_k = min(self.index.ntotal, k * 3 if min_score is not None else k)
        scores, indices = self.index.search(query_embedding, search_k)
        results = []
        for raw, idx in zip(scores[0], indices[0]):
            if not 0 <= idx < len(self.document_chunks):
                raise RuntimeError("Identifiant FAISS incohérent.")
            raw_score = float(raw)
            if min_score is not None and raw_score < min_score:
                continue
            chunk = self.document_chunks[idx]
            results.append({"score": raw_score * 100, "raw_score": raw_score,
                            "text": chunk["text"], "metadata": chunk["metadata"]})
        results.sort(key=lambda result: result["score"], reverse=True)
        logger.info("%s chunks retrouvés.", min(k, len(results)))
        return results[:k]
