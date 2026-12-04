from pypdf import PdfReader

PDF_PATH = "data/Lecture 3(embedded).pdf"   # change to your actual filename


def chunk_text(text, chunk_size=500, overlap=50):
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    step = chunk_size - overlap

    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += step

    return chunks


def load_and_chunk(pdf_path, chunk_size=500, overlap=50):
    reader = PdfReader(pdf_path)
    all_chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for piece in chunk_text(text, chunk_size, overlap):
            all_chunks.append({"text": piece, "page": page_number})

    return all_chunks


if __name__ == "__main__":
    # quick test of the chunker on a plain string
    print(chunk_text("abcdefghijklmnopqrstuvwxyz", chunk_size=10, overlap=3))
    print()

    # real run on your PDF
    chunks = load_and_chunk(PDF_PATH)
    print("Total chunks:", len(chunks))

    for chunk in chunks[:3]:
        print("--- page", chunk["page"], "---")
        print(chunk["text"])
        print()