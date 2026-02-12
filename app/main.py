import os
import logging
from typing import Optional

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from app.chains import build_chain
from app.session_store import create_session, save_message

from app.auth import AuthContext, get_auth_context
from app.vectorstore import format_docs, retrieve_with_scores


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)



app = FastAPI()


chain = build_chain()


class Query(BaseModel):
    query: str
    conversation_id: str = Field(default="default", min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    session_id: Optional[str] = Field(
        default=None,
        description="Optional session ID"
    )

# authentication based on roles / JWT / session management c
# an be added here to identify users and manage sessions accordingly.

@app.post("/chat")
def chat(
    data: Query,
    auth: AuthContext = Depends(get_auth_context),
):
    try:

        # Derive trust-sensitive fields from auth only.
        session_id = data.session_id
        
        if not session_id:
                    session_id = create_session(
                        user_id=auth.user_id,
                        tenant_id=auth.tenant_id
                    )
                    logger.info(f"New session created: {session_id}")



        namespace = auth.namespace
        # # session_id = f"{auth.tenant_id}:{auth.user_id}:{data.conversation_id}"
        # session_id = auth.session_id


        # Save user message
        save_message(session_id, "user", data.query)


  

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

        reply_text =  response.content

        # Save AI response
        save_message(session_id, "ai", reply_text)


        payload = {"reply": response.content, "session_id": session_id}

        return payload
    
    except Exception as e:
        logger.exception("Chat failed")
        return {"error": str(e)}
    

@app.get("/health")
def health():
    return {"status": "ok"}


