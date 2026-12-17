from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_classic.output_parsers import StructuredOutputParser


model = ChatOllama(model="qwen2.5-coder-7b-16k:latest")

parser = StructuredOutputParser.from_response_schemas([
    {
        "name": "name",
        "description": "The name of the fictional person",
        "type": "string"
    },
    {
        "name": "age",
        "description": "The age of the fictional person",
        "type": "integer"
    },
    {
        "name": "city",
        "description": "The city where the fictional person lives",
        "type": "string"
    }
])

template = PromptTemplate(
    template="Give me then name, age, and city of a fictional person \n {format_instruction}",
    input_variables=[],
    partial_variables={"format_instruction": parser.get_format_instructions()}
)

chain = template | model | parser

result = chain.invoke({})
print(result)