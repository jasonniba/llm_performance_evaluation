
import argparse
import json
import logging
from pathlib import Path
from datetime import datetime
from time import perf_counter

import pandas as pd

from mistralai.client import MistralClient
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings

from ragas import evaluate, EvaluationDataset
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig

from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    FactualCorrectness
)

from utils.config import (
    MISTRAL_API_KEY,
    MODEL_NAME,
    EMBEDDING_MODEL
)

from utils.vector_store import VectorStoreManager
from rag_service import ask_rag


# 1. Configuration des chemins
BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "evaluation" / "test_dataset.json"
RESULTS_DIR = BASE_DIR / "evaluation" / "results"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# 2. Chargement du dataset
def load_dataset():

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


# 3. Generation des reponses du RAG
def collect_responses(test_cases, output_dir):

    client = MistralClient(api_key=MISTRAL_API_KEY)
    vector_store = VectorStoreManager()

    if vector_store.index is None or not vector_store.document_chunks:
        raise RuntimeError("Index FAISS ou chunks indisponibles.")

    records = []

    for test in test_cases:

        logging.info(
            f"Test {test['id']} : {test['user_input']}"
        )

        start = perf_counter()

        result = ask_rag(
            question=test["user_input"],
            vector_store_manager=vector_store,
            client=client
        )

        latency = perf_counter() - start

        record = {
            "id": test["id"],
            "category": test["category"],
            "source": test["source"],
            "user_input": test["user_input"],
            "reference": test["reference"],
            "response": result["answer"],
            "retrieved_contexts": result["retrieved_contexts"],
            "latency_seconds": round(latency, 3),
            "errors": result["errors"],
            "model": MODEL_NAME,
            "embedding_model": EMBEDDING_MODEL,
            "status": "ready"
        }

        # Identifier les erreurs techniques
        if record["errors"]:
            record["status"] = "technical_error"

        elif not record["retrieved_contexts"]:
            record["status"] = "empty_context"

        elif record["category"] in (
            "hors_contexte",
            "information_indisponible"
        ):
            record["status"] = "manual_review"

        records.append(record)

        # Sauvegarde progressive des reponses
        with (output_dir / "baseline_raw.json").open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                records,
                file,
                ensure_ascii=False,
                indent=4
            )

        if record["status"] == "technical_error":
            logging.error(
                "Erreur technique : arret de la collecte."
            )
            break

    return records


# 4. Configuration du LLM evaluateur
def build_evaluator():

    evaluator_llm = LangchainLLMWrapper(
        ChatMistralAI(
            model=MODEL_NAME,
            temperature=0,
            api_key=MISTRAL_API_KEY,
            max_retries=1
        )
    )

    evaluator_embeddings = LangchainEmbeddingsWrapper(
        MistralAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=MISTRAL_API_KEY,
            max_retries=1
        )
    )

    return evaluator_llm, evaluator_embeddings


# 5. Calcul des metriques RAGAS
def evaluate_responses(records, output_dir):

    valid_records = [
        row for row in records
        if row["status"] == "ready"
    ]

    metrics = [
        Faithfulness(),
        ResponseRelevancy(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
        FactualCorrectness(mode="f1")
    ]

    metric_names = [metric.name for metric in metrics]

    # Initialiser les colonnes de scores
    for row in records:

        for name in metric_names:
            row[name] = None

    if valid_records:

        evaluation_data = [
            {
                "user_input": row["user_input"],
                "response": row["response"],
                "retrieved_contexts": row["retrieved_contexts"],
                "reference": row["reference"]
            }
            for row in valid_records
        ]

        dataset = EvaluationDataset.from_list(
            evaluation_data
        )

        evaluator_llm, evaluator_embeddings = build_evaluator()

        results = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
            run_config=RunConfig(
                max_workers=1,
                max_retries=1,
                timeout=120
            ),
            raise_exceptions=False
        )

        # Conversion des resultats en DataFrame
        scores = results.to_pandas()

        # Sauvegarde immediate des scores bruts
        scores.to_csv(
            output_dir / "ragas_raw_scores.csv",
            index=False,
            encoding="utf-8-sig"
        )

        # Harmonisation des noms de colonnes
        scores = scores.rename(
            columns={
                "factual_correctness(mode=f1)": "factual_correctness"
            }
        )

        # Verification des colonnes disponibles
        missing_columns = [
            name for name in metric_names
            if name not in scores.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Colonnes RAGAS manquantes : {missing_columns}. "
                f"Colonnes disponibles : {scores.columns.tolist()}"
            )

        print(
            "\nColonnes disponibles :",
            scores.columns.tolist()
        )

        # Verification du nombre de resultats
        if len(scores) != len(valid_records):
            raise ValueError(
                "Le nombre de scores ne correspond pas "
                "au nombre de questions evaluees."
            )

        # Associer chaque score a son test d'origine
        for position, row in enumerate(valid_records):

            for name in metric_names:

                value = scores.iloc[position][name]

                row[name] = (
                    float(value) if pd.notna(value) else None
                )

            if all(
                row[name] is not None
                for name in metric_names
            ):
                row["status"] = "evaluated"

            else:
                row["status"] = "partial_evaluation"

    # 6. Export des resultats detailles
    df = pd.DataFrame(records)

    for name in metric_names:

        df[name] = pd.to_numeric(
            df[name],
            errors="coerce"
        )

    df.to_csv(
        output_dir / "baseline_scores.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 7. Moyennes par categorie
    summary = df.groupby("category")[
        metric_names + ["latency_seconds"]
    ].mean()

    summary["test_count"] = (
        df.groupby("category").size()
    )

    for name in metric_names:

        summary[f"{name}_count"] = (
            df.groupby("category")[name].count()
        )

    summary.to_csv(
        output_dir / "baseline_summary.csv",
        encoding="utf-8-sig"
    )

    # Affichage des resultats
    print("\n--- SCORES MOYENS ---")
    print(df[metric_names].mean().round(3))

    print("\n--- NOMBRE DE SCORES VALIDES ---")
    print(df[metric_names].count())

    print("\n--- RESULTATS PAR CATEGORIE ---")
    print(summary.round(3))

    print("\n--- STATUT DES TESTS ---")
    print(df["status"].value_counts())


# 8. Fonction principale
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Nombre de questions a evaluer"
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Chemin vers un fichier baseline_raw.json existant"
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error(
            "--limit doit etre superieur ou egal a 1"
        )

    if not MISTRAL_API_KEY:
        raise ValueError("Cle API Mistral manquante.")

    # Reutiliser les reponses deja generees
    if args.resume is not None:

        raw_path = args.resume.resolve()

        if not raw_path.is_file():
            raise FileNotFoundError(
                f"Fichier introuvable : {raw_path}"
            )

        with raw_path.open("r", encoding="utf-8") as file:
            records = json.load(file)

        if not records:
            raise ValueError("Le fichier de reprise est vide.")

        output_dir = raw_path.parent

        print(
            f"Reprise de {len(records)} question(s) "
            "sans nouvelle generation du RAG."
        )

    # Nouvelle evaluation
    else:

        test_cases = load_dataset()[:args.limit]

        if not test_cases:
            raise ValueError("Le dataset est vide.")

        run_id = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        output_dir = RESULTS_DIR / run_id

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        print(
            f"Nombre de tests selectionnes : {len(test_cases)}"
        )

        print(f"Modele evalue : {MODEL_NAME}")

        records = collect_responses(
            test_cases,
            output_dir
        )

    # Arret en cas d'erreur technique
    if any(
        row["status"] == "technical_error"
        for row in records
    ):

        print(
            "Evaluation suspendue : "
            "verifier les erreurs techniques."
        )

        print(f"Reponses collectees : {output_dir}")

        return

    # Lancement de l'evaluation RAGAS
    evaluate_responses(
        records,
        output_dir
    )

    print(
        f"\nResultats sauvegardes dans : {output_dir}"
    )


if __name__ == "__main__":
    main()
