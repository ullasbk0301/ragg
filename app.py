import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from langchain_community.llms import Ollama
import faiss
import numpy as np

# ------------------------
# Load PDF
# ------------------------
loader = PyMuPDFLoader("new.pdf")
docs = loader.load()

# ------------------------
# Split into chunks
# ------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(docs)

texts = [chunk.page_content for chunk in chunks]

# ------------------------
# Embeddings
# ------------------------
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = embed_model.encode(texts)

# ------------------------
# FAISS Index
# ------------------------
dimension = len(embeddings[0])
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

# ------------------------
# LLM (Ollama)
# ------------------------
llm = Ollama(model="phi")

# ------------------------
# Streamlit UI
# ------------------------
st.title("📄 RAG Chatbot")

query = st.text_input("Ask a question:")

if query:
    # Embed query
    query_vec = embed_model.encode([query])

    # Search
    D, I = index.search(np.array(query_vec), k=3)

    # Get context
    results = [texts[i] for i in I[0]]
    context = "\n".join(results)

    # Prompt
    prompt = f"""
Answer ONLY using the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {query}
"""

    # Get response
    response = llm.invoke(prompt)

    # Display
    st.subheader("Answer:")
    st.write(response)
    st.subheader("Context used:")
    st.write(context)