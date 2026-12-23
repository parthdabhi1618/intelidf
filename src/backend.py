import ollama

from .pdf_loader import build_chunks
from .embeddings import search, search_retrive


CHAT_MODEL="qwen3:0.6b-q8_0"

def respond_stream(question,source,k=3):
    ranked_message = search_retrive(question,build_chunks(source))
    message = "\n\n".join(text["chunk"] for text in ranked_message[:k])
    rag_message = [
        {
            "role": "system",
            "content": (
                "Answer using only the provided context. If unsure, say so.\n\n"
                            f"Context:\n{message}"
                        )
        },
        {
            "role": "user",
            "content": question
        }
    ]

    for chunk in ollama.chat(
        model=CHAT_MODEL,
        messages = rag_message,
        think=True,
        stream=True):
            yield chunk["message"]["content"]
