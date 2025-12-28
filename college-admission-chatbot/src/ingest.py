import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings

DATA_DIR = "data"
DB_DIR = "embeddings/faiss_index"

def ingest():
    docs = []
    for file in os.listdir(DATA_DIR):
        if file.endswith(".txt"):
            docs.extend(TextLoader(os.path.join(DATA_DIR, file)).load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model="llama3")

    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(DB_DIR)

    print("✅ Documents indexed successfully")

if __name__ == "__main__":
    ingest()
