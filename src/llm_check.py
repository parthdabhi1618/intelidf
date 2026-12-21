import ollama

# chat
response = ollama.chat(
    model="qwen3.5:2b-mlx",
    messages=[{"role":"user","content":"Explain RAG in one santance."}]
)

print(response["message"]["content"])


# embeddings
result = ollama.embed(
    model="nomic-embed-text:latest",
    input="This is elon musk."
)

vector = result["embeddings"][0]
print(len(vector))
print(vector[:5])
print(len(result["embeddings"]))
