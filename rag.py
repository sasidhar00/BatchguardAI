import os
from langchain.vectorstores import FAISS
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.docstore.document import Document
from ollama import Ollama

KB_PATH = "knowledge_base"
VECTORSTORE_PATH = "vectorstore/faiss_index"

embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
ollama_client = Ollama()

def load_docs():
    docs = []
    for file in os.listdir(KB_PATH):
        if file.endswith(".txt"):
            with open(os.path.join(KB_PATH, file), "r", encoding="utf-8") as f:
                docs.append(Document(page_content=f.read(), metadata={"source": file}))
    return docs

def create_vectorstore():
    docs = load_docs()
    if not os.path.exists("vectorstore"):
        os.makedirs("vectorstore")
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(VECTORSTORE_PATH)
    return vectorstore

def load_vectorstore():
    return FAISS.load_local(VECTORSTORE_PATH, embeddings)

def rag_answer(query):
    vectorstore = load_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k":3})
    docs = retriever.get_relevant_documents(query)
    context = "\n".join([doc.page_content for doc in docs])
    prompt = f"Answer using ONLY the context below. If unknown, say 'Unknown'.\n\nContext:\n{context}\n\nQuestion: {query}"
    response = ollama_client.chat(model="llama2", prompt=prompt)
    return response['text']