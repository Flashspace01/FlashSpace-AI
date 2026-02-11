import os
import logging
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger(__name__)


def load_prompt(path: str, default: str) -> str:

    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()

    except Exception:
        logger.warning(f"Prompt missing: {path}")
        return default


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

system_prompt = load_prompt(
    os.path.join(BASE_DIR, "prompts", "system.txt"),
    "You are a helpful AI assistant."
)

user_prompt = load_prompt(
    os.path.join(BASE_DIR, "prompts", "user.txt"),
    "{question}"
)


chat_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", user_prompt)
])
