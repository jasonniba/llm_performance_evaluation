
import logging

from mistralai.models.chat_completion import ChatMessage
from utils.config import MODEL_NAME, SEARCH_K


# Prompt original du prototype SportSee
SYSTEM_PROMPT = """Tu es 'NBA Analyst AI', un assistant expert sur la ligue de basketball NBA.
Ta mission est de répondre aux questions des fans en animant le débat.

---
{context_str}
---

QUESTION DU FAN:
{question}

RÉPONSE DE L'ANALYSTE NBA:"""


def ask_rag(question, vector_store_manager, client):
    """
    Exécute la chaîne RAG et retourne la réponse
    ainsi que les contextes récupérés.
    """

    errors = []

    # 1. Recherche des documents pertinents
    try:
        search_results = vector_store_manager.search(
            question,
            k=SEARCH_K
        )
    except Exception:
        logging.exception("Erreur de recherche vectorielle")
        search_results = []
        errors.append("Erreur de recherche vectorielle")

    # 2. Extraction des contextes pour RAGAS
    contexts = [
        result["text"]
        for result in search_results
    ]

    # 3. Construction du contexte pour le LLM
    context_str = "\n\n---\n\n".join([
        f"Source: {res['metadata'].get('source', 'Inconnue')} "
        f"(Score: {res['score']:.1f}%)\n"
        f"Contenu: {res['text']}"
        for res in search_results
    ])

    if not search_results:
        context_str = (
            "Aucune information pertinente trouvée dans la "
            "base de connaissances pour cette question."
        )

    # 4. Construction du prompt final
    final_prompt = SYSTEM_PROMPT.format(
        context_str=context_str,
        question=question
    )

    # 5. Génération de la réponse
    messages = [
        ChatMessage(role="user", content=final_prompt)
    ]

    try:
        response = client.chat(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.1
        )

        if response.choices:
            answer = response.choices[0].message.content
        else:
            answer = (
                "Désolé, je n'ai pas pu générer de "
                "réponse valide pour le moment."
            )
            errors.append("Aucune réponse retournée par le LLM")

    except Exception:
        logging.exception("Erreur API Mistral")
        answer = (
            "Je suis désolé, une erreur technique "
            "m'empêche de répondre. Veuillez réessayer plus tard."
        )
        errors.append("Erreur API Mistral")

    # 6. Retour des résultats
    return {
        "question": question,
        "answer": answer,
        "retrieved_contexts": contexts,
        "search_results": search_results,
        "errors": errors
    }
