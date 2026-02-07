from fastapi import Depends, FastAPI
from pydantic import BaseModel
from app.chains import build_chain
from pydantic import Field

from app.auth import AuthContext, get_auth_context

app = FastAPI()

chain = build_chain()


class Query(BaseModel):
    query: str
    conversation_id: str = Field(default="default", min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")

# authentication based on roles / JWT / session management c
# an be added here to identify users and manage sessions accordingly.

@app.post("/chat")
def chat(data: Query, auth: AuthContext = Depends(get_auth_context)):

    # Derive trust-sensitive fields from auth only.
    namespace = auth.namespace
    session_id = f"{auth.tenant_id}:{auth.user_id}:{data.conversation_id}"

    response = chain.invoke(
        {"question": data.query},
        config={"configurable": {"session_id": session_id, "namespace": namespace}}
    )

    return {"reply": response.content}
