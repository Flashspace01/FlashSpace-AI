import logging
from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.chains import build_chain

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

app = FastAPI()

chain = build_chain()


class Query(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)


@app.post("/chat")
def chat(data: Query):

    try:
        response = chain.invoke(
            {"question": data.query},
            config={"configurable": {"session_id": "user1"}}
        )

        return {"reply": response.content}

    except TimeoutError:
        logger.error("LLM timeout")
        return {"error": "AI service timeout. Try again later."}

    except ConnectionError:
        logger.error("Network error")
        return {"error": "Network issue. Try again later."}

    except Exception as e:
        logger.exception("Chat failed")
        return {"error": "AI service temporarily unavailable"}


@app.get("/health")
def health():
    return {"status": "ok"}
