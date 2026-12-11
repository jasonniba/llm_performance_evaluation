import streamlit as st
import logging
from mistralai.client import MistralClient
from utils.config import (
    MISTRAL_API_KEY,
    MODEL_NAME,
    APP_TITLE,
    NAME
)

from utils.vector_store import VectorStoreManager
from rag_service import ask_rag


# Configuration des logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# Vérification de la clé API
if not MISTRAL_API_KEY:
    st.error("Clé API Mistral introuvable dans le fichier .env")
    st.stop()


# Chargement des ressources
@st.cache_resource
def load_resources():
    client = MistralClient(api_key=MISTRAL_API_KEY)
    vector_store_manager = VectorStoreManager()

    if (
        vector_store_manager.index is None
        or not vector_store_manager.document_chunks
    ):
        raise RuntimeError("Index FAISS ou chunks indisponibles")

    return client, vector_store_manager


try:
    client, vector_store_manager = load_resources()
except Exception:
    logging.exception("Erreur de chargement des ressources")
    st.error("Impossible de charger les ressources du RAG.")
    st.stop()


# Interface Streamlit
st.title(APP_TITLE)
st.caption(f"Assistant virtuel pour {NAME} | Modèle: {MODEL_NAME}")


# Initialisation de la conversation
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                f"Bonjour ! Je suis votre analyste IA pour la {NAME}. "
                "Posez-moi vos questions sur les équipes, les joueurs "
                "ou les statistiques, et je vous répondrai en me "
                "basant sur les données les plus récentes."
            )
        }
    ]


# Affichage de l'historique
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


# Saisie de la question
if prompt := st.chat_input(f"Posez votre question sur la {NAME}..."):

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.write(prompt)

    # Appel du moteur RAG
    with st.chat_message("assistant"):
        with st.spinner("Analyse en cours..."):

            result = ask_rag(
                question=prompt,
                vector_store_manager=vector_store_manager,
                client=client
            )

        answer = result["answer"]
        st.write(answer)

        for error in result["errors"]:
            st.warning(error)

    # Sauvegarde de la réponse
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })


# Pied de page
st.markdown("---")
st.caption("Powered by Mistral AI & Faiss | Data-driven NBA Insights")
