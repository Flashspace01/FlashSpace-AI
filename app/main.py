import os
import logging

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from app.chains import build_chain

from app.auth import AuthContext, get_auth_context
from app.vectorstore import format_docs, retrieve_with_scores

app = FastAPI()

logger = logging.getLogger(__name__)

chain = build_chain()


class Query(BaseModel):
    query: str
    conversation_id: str = Field(default="default", min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")

# authentication based on roles / JWT / session management c
# an be added here to identify users and manage sessions accordingly.

@app.post("/chat")
def chat(
    data: Query,
    auth: AuthContext = Depends(get_auth_context),
):

    # Derive trust-sensitive fields from auth only.
    namespace = auth.namespace
    session_id = f"{auth.tenant_id}:{auth.user_id}:{data.conversation_id}"

    logger.info("/chat namespace=%s session_id=%s query=%r", namespace, session_id, data.query)

    docs = []
    context = ""

    try:
        docs, _scores = retrieve_with_scores(namespace=namespace, query=data.query, k=4)
        context = format_docs(docs)
        logger.info("retrieved_docs=%s context_chars=%s", len(docs), len(context))
    except Exception as exc:
        logger.exception("Retrieval failed; continuing with empty context")
        context = ""

    response = chain.invoke(
        {"question": data.query, "context": context},
        config={"configurable": {"session_id": session_id, "namespace": namespace}}
    )

    payload = {"reply": response.content}

    return payload


