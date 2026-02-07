import os
from functools import lru_cache
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings


# Load env regardless of where uvicorn is started from.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))


class _SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Install it or set OPENAI_API_KEY to use OpenAI embeddings."
            ) from exc

        self._model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(text, normalize_embeddings=True)
        return vector.tolist()


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Return embeddings implementation.

    Priority:
    1) If OPENAI_API_KEY is set -> OpenAI embeddings
    2) Else -> local SentenceTransformer model (default: BAAI/bge-base-en-v1.5)
    """

    provider = (os.getenv("EMBEDDINGS_PROVIDER") or "").strip().lower()
    openai_key_present = bool(os.getenv("OPENAI_API_KEY"))

    if provider in ("openai", "") and openai_key_present:
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        return OpenAIEmbeddings(model=model)

    if provider in ("hf", "huggingface", "bge", "sentence-transformers", "st", ""):
        model_name = os.getenv("HF_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
        return _SentenceTransformerEmbeddings(model_name=model_name)

    raise RuntimeError(
        "Unsupported EMBEDDINGS_PROVIDER. Use 'openai' or 'huggingface' (sentence-transformers)."
    )


def _env(name: str) -> Optional[str]:
    value = os.getenv(name)
    return value if value else None


def _require_env(name: str) -> str:
    value = _env(name)
    if not value:
        raise RuntimeError(f"Missing required env var: {name}")
    return value


def get_pinecone_vectorstore(namespace: Optional[str] = None):
    """Create a Pinecone-backed vector store.

    Namespace is intentionally a runtime argument so you can isolate embeddings per role
    (e.g. 'user', 'admin', 'partner', 'affiliate', 'sales').
    """

    try:
        from pinecone import Pinecone  # type: ignore
        from langchain_pinecone import PineconeVectorStore  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Pinecone dependencies not installed. Install 'pinecone' and 'langchain-pinecone'."
        ) from exc

    api_key = _require_env("PINECONE_API_KEY")
    index_name = _require_env("PINECONE_INDEX_NAME")
    text_key = os.getenv("PINECONE_TEXT_KEY", "text")

    pc = Pinecone(api_key=api_key)
    index = pc.Index(index_name)

    return PineconeVectorStore(
        index=index,
        embedding=get_embeddings(),
        text_key=text_key,
        namespace=namespace,
    )


def get_retriever(*, namespace: Optional[str], k: int = 4):
    vectorstore = get_pinecone_vectorstore(namespace=namespace)
    return vectorstore.as_retriever(search_kwargs={"k": k})


def upsert_texts(
    *,
    namespace: Optional[str],
    texts: list[str],
    metadatas: Optional[list[dict[str, Any]]] = None,
    ids: Optional[list[str]] = None,
):
    vectorstore = get_pinecone_vectorstore(namespace=namespace)
    return vectorstore.add_texts(texts=texts, metadatas=metadatas, ids=ids)
