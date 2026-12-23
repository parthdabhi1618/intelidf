import sys

from ollama import embed

from .pdf_loader import build_chunks
from .similarity import cosine_similarity

EMBED_MODEL = "nomic-embed-text"


def embed_query(ques):
    qVector = embed(
        model=EMBED_MODEL,
        input=f"search_query: {ques}"
    )
    return qVector["embeddings"][0]

def embed_chunk(chunk):
    cVector = embed(
        model=EMBED_MODEL,
        input=f"search_document: {chunk}"
    )
    return cVector["embeddings"][0]

def embed_chunks(chunks_info):
    for chunk in chunks_info:
        chunk["embeddings"]=embed_chunk(chunk["chunk"])
    return chunks_info

def top_k_similar_info(question_vector, chunks_vector, top_k):
    res = []
    i=0
    for chunk in chunks_vector:
        chunk["score"]=cosine_similarity(question_vector,chunk["embeddings"])
    chunks_vector = sorted(chunks_vector, key = lambda chunk:chunk["score"],reverse=True)

    while i<top_k:
        curr_info = chunks_vector[i]
        res.append(
            {
                "page": curr_info["page"],
                "score": curr_info["score"],
                "chunk_first_100": curr_info["chunk"][:100]
            }
        )
        i+=1
    return res



def search(question,chunks,k=3):
    qVector = embed_query(question)
    cVectors = embed_chunks(chunks)
    result = top_k_similar_info(qVector, cVectors,k)
    yield "Building chunk sample: "
    for chunk in result:
        yield chunk

def search_retrive(question,chunks):
    qVector = embed_query(question)
    cVectors = embed_chunks(chunks)
    for chunk in cVectors:
        chunk["score"]=cosine_similarity(qVector,chunk["embeddings"])
    chunks_vector = sorted(cVectors, key = lambda chunk:chunk["score"],reverse=True)
    result = chunks_vector
    return result

def main():
    source = sys.argv[1]
    question = input("What are you looking for in that pdf: \n")
    k = int(input("k = "))
    chunks = build_chunks(source)
    res = search(question,chunks,k)
    print(res)

if __name__ == "__main__":
    main()
