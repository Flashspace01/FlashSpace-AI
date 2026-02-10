from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import os


def load_prompt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read().strip()



BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


system_prompt = load_prompt(os.path.join(BASE_DIR, "prompts", "system.txt"))
user_prompt = load_prompt(os.path.join(BASE_DIR, "prompts", "user.txt"))


chat_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder("history"),
    ("human", user_prompt)
])
