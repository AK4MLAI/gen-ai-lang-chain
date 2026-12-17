from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

model = ChatOllama(model="qwen2.5-coder-7b-16k:latest")

class Person(BaseModel):
    name: str = Field(..., description="The name of the fictional person")
    age: int = Field(..., description="The age of the fictional person")
    city: str = Field(..., description="The city where the fictional person lives")

parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template="Give me then name, age, and city of a fictional {place} \n {format_instruction}",
    input_variables=["place"],
    partial_variables={"format_instruction": parser.get_format_instructions()}
)

chain = template | model | parser

result = chain.invoke({"place": "India"})
print(result)