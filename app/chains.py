from app.llm import get_llm
from app.prompts import chat_prompt
from app.memory import get_session_history

from app.vectorstore import get_retriever

from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough,
    RunnableWithMessageHistory,
)


def _namespace_from_config(config) -> str | None:
    if not config:
        return None
    configurable = config.get("configurable") or {}
    namespace = configurable.get("namespace")
    return str(namespace) if namespace else None


def _format_docs(docs) -> str:
    return "\n\n".join(getattr(d, "page_content", str(d)) for d in (docs or []))


def build_chain():
    llm = get_llm()

    def _get_context(inputs, config):
        question = inputs.get("question", "")
        namespace = _namespace_from_config(config)

        # If Pinecone isn't configured/installed, just return empty context.
        try:
            retriever = get_retriever(namespace=namespace, k=4)
            docs = retriever.invoke(question)
            return _format_docs(docs)
        except Exception:
            return ""

    add_context = RunnablePassthrough.assign(
        context=RunnableLambda(_get_context)
    )

    chain = add_context | chat_prompt | llm

    chain_with_memory = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="history",
    )

    return chain_with_memory
