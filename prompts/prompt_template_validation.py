from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate

model = ChatOllama(model="qwen2.5-coder-7b-16k:latest")

paper_input_name = "XGBoost"
explanation_style = "Technical"
length_input_size = "Medium(3-5 paragraphs)"

# template
template = PromptTemplate(
template="""
Tell me about {paper_input} with {style_input} style and {length_input} length.
""",
input_variables=["paper_input", "style_input", "length_input"],
validate_template=True
)

prompt = template.invoke({
    "paper_input": paper_input_name,
    "style_input": explanation_style,
    "length_input": length_input_size
})

result = model.invoke(prompt)
print(result)

