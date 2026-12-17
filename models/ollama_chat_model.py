from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

model = ChatOllama(
    model="qwen2.5-coder-7b-16k:latest",
    temperature=0.7,
    # base_url="http://localhost:11434" # Default; change if hosted remotely
)

messages = [
    SystemMessage(content="You are a concise technical assistant."),
    HumanMessage(content="Explain how RAG works in two sentences."),
]

response = model.invoke(messages)
print(response.content)
