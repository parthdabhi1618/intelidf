from pypdf import PdfReader

def load_pages(path):
    pages=[]
    reader=PdfReader(path)
    for page,page_content in enumerate(reader.pages,start=1):
        text = page_content.extract_text() or ""
        pages.append({"page":page,"text":text.strip()})
    return pages

def text_to_chunks(text,size=800,overlap=150):
    start=0
    chunks=[]
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    while start<len(text):
        chunks.append(text[start:start+size])
        start += size - overlap
    return chunks

def build_chunks(path,size=800,overlap=150):
    chunks=[]
    for p in load_pages(path):
        for id,chunk in enumerate(text_to_chunks(p["text"],size,overlap),start=1):
            if chunk.strip():
                chunks.append(
                    {
                        "source":path,
                        "page":p["page"],
                        "chunk_id":id,
                        "chunk":chunk,
                    }
                )
    return chunks

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
            raise SystemExit("Usage: python script.py <path-to-pdf>")
    chunks = build_chunks(sys.argv[1],1000,100)
    print("Chunks length: ",len(chunks))
    print("Pages: ",chunks[-1]["page"])
    print("First Chunk")
    print(chunks[0])
