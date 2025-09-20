from src.helper import load_pdf, text_split, download_hugging_face
from langchain_community.vectorstores import Chroma
import os

# Load PDF data and split into chunks
extracted_data = load_pdf(data='data/')
text_chunks = text_split(extracted_data)

# Load sentence-transformers embedding model
embeddings = download_hugging_face()

 # folder where Chroma will save the vector store
persist_directory = "db" 

print("Uploading documents to Chroma DB. This may take a while...")
docsearch = Chroma.from_documents(
    documents=text_chunks,
    embedding=embeddings,
    persist_directory=persist_directory
)
docsearch.persist()
print("Indexing complete. You can now run the main application.")
