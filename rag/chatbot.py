import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from google import genai
import os
from dotenv import load_dotenv

# ================= ENV =================
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ================= UI =================
st.title("📄 PDF RAG Chatbot")

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

# ================= SAVE PDF =================
if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

# ================= INDEXING =================
if st.button("Prepare your PDF") and uploaded_file:

    loader = PyPDFLoader("temp.pdf")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=300
    )
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    QdrantVectorStore.from_documents(
        documents=chunks,
        url="http://localhost:6335",
        collection_name="CAT",
        embedding=embeddings
    )

    st.success("✅ PDF indexed successfully")
    st.session_state.ready = True

# ================= CHAT =================
if st.session_state.get("ready"):

    st.subheader("💬 Chat with your PDF")
    user_query = st.text_input("Ask a question")

    if user_query:

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vector_store = QdrantVectorStore.from_existing_collection(
            url="http://localhost:6335",
            collection_name="CAT",
            embedding=embeddings
        )

        results = vector_store.similarity_search(user_query, k=5)

        context = "\n\n".join(
            f"Page Content: {r.page_content}\nPage: {r.metadata.get('page_label')}"
            for r in results
        )

        SYSTEM_PROMPT = f"""
You are a helpful AI assistant.
Answer ONLY from the given PDF context.
Guide the user to the correct page number.

Context:
{context}
"""

        response = client.models.generate_content(
            model="gemini-flash-latest",
            contents=[
                {"role": "user", "parts": [{"text": SYSTEM_PROMPT}]},
                {"role": "user", "parts": [{"text": user_query}]}
            ]
        )

        st.markdown("### 🤖 Answer")
        st.write(response.text)
