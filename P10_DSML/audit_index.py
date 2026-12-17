"""Audit en lecture seule des fichiers FAISS et pickle locaux de confiance."""
import argparse
import pickle
from pathlib import Path

import faiss

from utils.validation import validate_chunks, validate_embeddings

BASE_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Audit local sans appel API")
    parser.add_argument("--index-dir", type=Path, default=BASE_DIR / "vector_db")
    parser.add_argument("--chunk-size", type=int, default=1500)
    args = parser.parse_args()

    index = faiss.read_index(str(args.index_dir / "faiss_index.idx"))
    # Ne charger que le pickle fourni avec le projet, jamais un fichier inconnu.
    with (args.index_dir / "document_chunks.pkl").open("rb") as file:
        chunks = pickle.load(file)

    chunks = validate_chunks(chunks, max_size=args.chunk_size)
    if index.ntotal != len(chunks):
        raise ValueError("Le nombre de chunks diffère du nombre de vecteurs.")
    vectors = index.reconstruct_n(0, index.ntotal)
    validate_embeddings(vectors, expected_count=len(chunks), expected_dim=index.d)

    print(f"Chunks valides : {len(chunks)}")
    print(f"Identifiants uniques : {len(chunks)}")
    print(f"Vecteurs FAISS : {index.ntotal}")
    print(f"Dimension : {index.d}")
    print(f"Taille maximale des chunks : {max(len(c['text']) for c in chunks)}")
    print("Vecteurs nuls, NaN ou Inf : aucun")
    print("Audit local réussi. Aucun fichier modifié, aucun appel API.")


if __name__ == "__main__":
    main()
