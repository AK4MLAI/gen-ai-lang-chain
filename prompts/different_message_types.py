from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_ollama import ChatOllama
import json

model = ChatOllama(model="qwen2.5-coder-7b-16k:latest")

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Tell me about the LangChain")
]

result = model.invoke(messages)
messages.append(AIMessage(content = result.content))
print(messages)

with open("prompts/chat_history.json", "w", encoding="utf-8") as file:
    json.dump([msg.dict() for msg in messages], file, indent=4, ensure_ascii=False)