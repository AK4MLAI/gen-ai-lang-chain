from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

model = ChatOllama(model="qwen2.5-coder-7b-16k:latest")

chat_template = ChatPromptTemplate([
    ("system", "You are a helpful {domain} expert."),
    ("human", "Explain in simple terms, what is {topic}")
])

prompt = chat_template.invoke({"domain": "science", "topic": "gravity"})

print(prompt)

result = model.invoke(prompt)
print(result)