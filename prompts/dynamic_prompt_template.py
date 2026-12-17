from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate

model = ChatOllama(model="qwen2.5-coder-7b-16k:latest")

paper_input_name = "BERT: Pre-training of Deep Bidirectional Transformers"
explanation_style = "Technical"
length_input_size = "Medium(3-5 paragraphs)"

# template
template = PromptTemplate(
template="""
Please summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {style_input}
Explanation Length: {length_input}
1. Mathematical Details:
- Include relevant mathematical equations if present in the paper.
- Explain the mathematical concepts using simple, intuitive code snippets where
applicable.
2. Analogies:
- Use relatable analogies to simplify complex ideas.
If certain information is not available in the paper, respond with: "Insufficient
information available" instead of guessing.
Ensure the summary is clear, accurate, and aligned with the provided style and length.
""",
input_variables=["paper_input", "style_input", "length_input"]
)

prompt = template.invoke({
    "paper_input": paper_input_name,
    "style_input": explanation_style,
    "length_input": length_input_size
})

result = model.invoke(prompt)
print(result)

