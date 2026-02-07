from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

## i am krishna

def get_llm():
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3
    )
