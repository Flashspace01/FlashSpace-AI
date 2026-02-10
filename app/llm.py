import os
import logging
from dotenv import load_dotenv

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))


class DummyLLM(BaseChatModel):

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):

        last_message = messages[-1].content if messages else ""

        ai_message = AIMessage(
            content=f"[DUMMY RESPONSE] You said: {last_message}"
        )

        generation = ChatGeneration(message=ai_message)

        return ChatResult(generations=[generation])

    @property
    def _llm_type(self):
        return "dummy"



def get_llm():

    api_key = os.getenv("OPENAI_API_KEY")


    if api_key:
        try:
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0.3,
                api_key=api_key
            )

        except Exception:
            logger.exception("OpenAI init failed, using dummy")
            return DummyLLM()

    # If no key → Dummy
    logger.warning("No OPENAI_API_KEY found, using Dummy LLM")
    return DummyLLM()
