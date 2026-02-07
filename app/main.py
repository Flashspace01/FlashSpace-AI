from fastapi import FastAPI
from pydantic import BaseModel
from app.chains import build_chain

app = FastAPI()

chain = build_chain()


class Query(BaseModel):
    query: str


@app.post("/chat")
def chat(data: Query):

    response = chain.invoke(
        {"question": data.query},
        config={"configurable": {"session_id": "user1"}}
    )

    return {"reply": response.content}
