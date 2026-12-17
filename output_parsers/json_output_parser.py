from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import JsonOutputParser

model = ChatOllama(model="qwen2.5-coder-7b-16k:latest")

parser = JsonOutputParser()

template = PromptTemplate(
    template="Give me then name, age, and city of a fictional person \n {format_instruction}",
    input_variables=[],
    partial_variables={"format_instruction": parser.get_format_instructions()}
)

chain = template | model | parser

result = chain.invoke({})
print(result)