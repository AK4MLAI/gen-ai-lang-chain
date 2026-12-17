from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate, load_prompt

model = ChatOllama(model="qwen2.5-coder-7b-16k:latest")

paper_input_name = "BERT: Pre-training of Deep Bidirectional Transformers"
explanation_style = "Technical"
length_input_size = "Medium(3-5 paragraphs)"

# Template
template = load_prompt("json_prompt_template.json")

prompt = template.invoke({
    "paper_input": paper_input_name,
    "style_input": explanation_style,
    "length_input": length_input_size
})

result = model.invoke(prompt)
print(result)

