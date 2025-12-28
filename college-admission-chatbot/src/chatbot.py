from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings

DB_DIR = "embeddings/faiss_index"

def run_chatbot():
    # Load embeddings + vector DB
    embeddings = OllamaEmbeddings(model="llama3")

    db = FAISS.load_local(
        DB_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = db.as_retriever(search_kwargs={"k": 3})

    llm = Ollama(
        model="llama3",
        temperature=0.2
    )

    print("\n🎓 College Admission Chatbot (FREE, LOCAL)")
    print("Type 'exit' to quit\n")

    while True:
        query = input("You: ")
        if query.lower() == "exit":
            break

        # Retrieve relevant docs
        docs = retriever.invoke(query)

        if not docs:
            print("\nBot: I don't have information related to that topic.\n")
            continue

        context = "\n".join(doc.page_content for doc in docs)

        prompt = f"""
You are a college admission assistant.
Answer ONLY using the context below.
If the answer is not in the context, say you don't know.

Context:
{context}

Question:
{query}

Answer:
"""

        answer = llm.invoke(prompt)
        print("\nBot:", answer, "\n")

if __name__ == "__main__":
    run_chatbot()
