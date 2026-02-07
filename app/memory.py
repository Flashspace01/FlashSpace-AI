import logging
from langchain_core.chat_history import InMemoryChatMessageHistory

logger = logging.getLogger(__name__)

_store = {}


def get_session_history(session_id: str):

    try:
        if session_id not in _store:
            _store[session_id] = InMemoryChatMessageHistory()

        return _store[session_id]

    except Exception:
        logger.error("Memory error, resetting session")
        return InMemoryChatMessageHistory()
