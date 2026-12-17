from langchain_ollama import ChatOllama
from typing import TypedDict

class Review(TypedDict):
    summary: str
    sentiment: str

model = ChatOllama(model="qwen2.5-coder-7b-16k:latest")

structured_model = model.with_structured_output(Review)

prompt = """The hardware is great, but the software feels bloated. There are too many
pre-installed apps that I can't remove. Also, the UI looks outdated compared to other
brands. Hoping for a software update to fix this."""

result = structured_model.invoke(prompt)
print(result)
print(type(result))