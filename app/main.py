# import logging
# from typing import Optional
#
# from fastapi import FastAPI, Depends
# from pydantic import BaseModel, Field
#
# from app.chains import build_chain
# from app.auth import get_auth_context, AuthContext
# from app.session_store import create_session, save_message
#
#
# # --------------------------------------------------
# # Logging
# # --------------------------------------------------
# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s | %(levelname)s | %(message)s"
# )
#
# logger = logging.getLogger(__name__)
#
#
# # --------------------------------------------------
# # App + Chain
# # --------------------------------------------------
# app = FastAPI()
# chain = build_chain()
#
#
# # --------------------------------------------------
# # Request Model
# # --------------------------------------------------
# class Query(BaseModel):
#     query: str = Field(..., min_length=1, max_length=2000)
#     session_id: Optional[str] = None
#
#
# # --------------------------------------------------
# # CHAT ENDPOINT (CLEAN VERSION)
# # --------------------------------------------------
# @app.post("/chat")
# def chat(
#     data: Query,
#     auth: AuthContext = Depends(get_auth_context)
# ):
#
#     try:
#         # ----------------------------
#         # SESSION HANDLING
#         # ----------------------------
#         session_id = data.session_id
#
#         if not session_id:
#             session_id = create_session(
#                 user_id=auth.user_id,
#                 tenant_id=auth.tenant_id
#             )
#
#         # Save user message
#         save_message(session_id, "user", data.query)
#
#         # ----------------------------
#         # LLM CALL
#         # ----------------------------
#         response = chain.invoke(
#             {"question": data.query},
#             config={
#                 "configurable": {
#                     "session_id": session_id
#                 }
#             }
#         )
#
#         reply_text = response.content
#
#         # Save AI response
#         save_message(session_id, "ai", reply_text)
#
#         # ----------------------------
#         # RETURN RESPONSE
#         # ----------------------------
#         return {
#             "reply": reply_text,
#             "session_id": session_id
#         }
#
#     except TimeoutError:
#         logger.error("LLM timeout")
#         return {"error": "AI service timeout. Try again later."}
#
#     except ConnectionError:
#         logger.error("Network error")
#         return {"error": "Network issue. Try again later."}
#
#     except Exception:
#         logger.exception("Chat failed")
#         return {"error": "AI service temporarily unavailable"}
#
#
# # --------------------------------------------------
# # HEALTH CHECK
# # --------------------------------------------------
# @app.get("/health")
# def health():
#     return {"status": "ok"}



import logging
from typing import Optional

from fastapi import FastAPI, Depends
from pydantic import BaseModel, Field

from app.chains import build_chain
from app.auth import get_auth_context, AuthContext
from app.session_store import create_session, save_message


# -----------------------------
# Logging
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI(
    title="AI Agent Backend",
    description="Production AI Agent with Session Memory",
    version="1.0"
)

chain = build_chain()


# -----------------------------
# Request Model (FINAL CLEAN)
# -----------------------------
class Query(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User message"
    )

    session_id: Optional[str] = Field(
        default=None,
        description="Optional session ID"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "Hello",
                "session_id": None
            }
        }
    }


# -----------------------------
# Chat Endpoint
# -----------------------------
@app.post("/chat")
def chat(
    data: Query,
    auth: AuthContext = Depends(get_auth_context)
):
    try:
        session_id = data.session_id

        if not session_id:
            session_id = create_session(
                user_id=auth.user_id,
                tenant_id=auth.tenant_id
            )
            logger.info(f"New session created: {session_id}")

        # Save user message
        save_message(session_id, "user", data.query)

        # LLM call
        response = chain.invoke(
            {"question": data.query},
            config={
                "configurable": {
                    "session_id": session_id
                }
            }
        )

        reply_text = response.content

        # Save AI response
        save_message(session_id, "ai", reply_text)

        return {
            "reply": reply_text,
            "session_id": session_id
        }

    except Exception as e:
        logger.exception("Chat failed")
        return {"error": str(e)}


# -----------------------------
# Health
# -----------------------------
@app.get("/health")
def health():
    return {"status": "ok"}
