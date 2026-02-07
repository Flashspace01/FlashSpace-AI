from app.llm import get_llm
from app.prompts import chat_prompt
from app.memory import get_session_history

from langchain_core.runnables import RunnableWithMessageHistory


def build_chain():
    llm = get_llm()

    chain = chat_prompt | llm

    chain_with_memory = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="history",
    )

    return chain_with_memory
