import os
import logging
from functools import lru_cache
from typing import Any, Optional, List

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings




logger = logging.getLogger(__name__)




BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))




class _DummyEmbeddings(Embeddings):
    """Fallback when embeddings fail"""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[0.0] * 384 for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        return [0.0] * 384




class _SentenceTransformerEmbeddings(Embeddings):

    def __init__(self, model_name: str):

        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name)

        except Exception:
            logger.exception("SentenceTransformer init failed")
            raise RuntimeError("Local embeddings unavailable")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:

        try:
            vectors = self._model.encode(
                texts, normalize_embeddings=True
            )
            return vectors.tolist()

        except Exception:
            logger.exception("Local embedding failed")
            return _DummyEmbeddings().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:

        try:
            vector = self._model.encode(
                text, normalize_embeddings=True
            )
            return vector.tolist()

        except Exception:
            logger.exception("Local query embedding failed")
            return _DummyEmbeddings().embed_query(text)


# --------------------------------------------------
# Embeddings Factory (Safe)
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:

    try:
        provider = (os.getenv("EMBEDDINGS_PROVIDER") or "").strip().lower()
        openai_key_present = bool(os.getenv("OPENAI_API_KEY"))

        # OpenAI embeddings
        if provider in ("openai", "") and openai_key_present:

            model = os.getenv(
                "OPENAI_EMBEDDING_MODEL",
                "text-embedding-3-small"
            )

            return OpenAIEmbeddings(model=model)

        # Local embeddings
        if provider in (
            "hf", "huggingface", "bge",
            "sentence-transformers", "st", ""
        ):

            model_name = os.getenv(
                "HF_EMBEDDING_MODEL",
                "BAAI/bge-base-en-v1.5"
            )

            return _SentenceTransformerEmbeddings(
                model_name=model_name
            )

        raise ValueError("Unsupported EMBEDDINGS_PROVIDER")

    except Exception:
        logger.exception("Embedding provider init failed")

        # Final fallback
        return _DummyEmbeddings()


# --------------------------------------------------
# Env Helpers
# --------------------------------------------------

def _env(name: str) -> Optional[str]:
    value = os.getenv(name)
    return value if value else None


def _require_env(name: str) -> Optional[str]:

    value = _env(name)

    if not value:
        logger.warning(f"Missing env var: {name}")
        return None

    return value




def get_pinecone_vectorstore(
    namespace: Optional[str] = None
):

    try:
        from pinecone import Pinecone  # type: ignore
        from langchain_pinecone import PineconeVectorStore  # type: ignore

        api_key = _require_env("PINECONE_API_KEY")
        index_name = _require_env("PINECONE_INDEX_NAME")

        if not api_key or not index_name:
            raise RuntimeError("Pinecone config missing")

        text_key = os.getenv("PINECONE_TEXT_KEY", "text")

        pc = Pinecone(api_key=api_key)
        index = pc.Index(index_name)

        return PineconeVectorStore(
            index=index,
            embedding=get_embeddings(),
            text_key=text_key,
            namespace=namespace,
        )

    except Exception:
        logger.exception("Pinecone init failed")
        return None



class _EmptyRetriever:
    """Fallback retriever"""

    def get_relevant_documents(self, query: str):
        return []


def get_retriever(*, namespace: Optional[str], k: int = 4):

    try:
        vectorstore = get_pinecone_vectorstore(namespace)

        if not vectorstore:
            return _EmptyRetriever()

        return vectorstore.as_retriever(
            search_kwargs={"k": k}
        )

    except Exception:
        logger.exception("Retriever creation failed")
        return _EmptyRetriever()




def upsert_texts(
    *,
    namespace: Optional[str],
    texts: list[str],
    metadatas: Optional[list[dict[str, Any]]] = None,
    ids: Optional[list[str]] = None,
):

    try:
        vectorstore = get_pinecone_vectorstore(namespace)

        if not vectorstore:
            logger.warning("Upsert skipped (no vectorstore)")
            return []

        return vectorstore.add_texts(
            texts=texts,
            metadatas=metadatas,
            ids=ids,
        )

    except Exception:
        logger.exception("Upsert failed")
        return []
