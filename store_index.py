from src.helper import load_pdf, text_split, download_hugging_face
from langchain_community.vectorstores import Chroma

documents = load_pdf("data/")
chunks = text_split(documents)
embeddings = download_hugging_face()

db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="db"
)

db.persist()
print(f"Indexed {len(chunks)} chunks")
