from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import json

from langchain_ollama import ChatOllama

model = ChatOllama(model="qwen2.5-coder-7b-16k:latest")

chat_template = ChatPromptTemplate([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

with open("prompts/chat_history.json", "r", encoding="utf-8") as file:
    chat_history = json.load(file)

prompt = chat_template.invoke({"chat_history": chat_history, "input": "Tell me about the chain"})

print(prompt)

result = model.invoke(prompt)
print(result.content)
