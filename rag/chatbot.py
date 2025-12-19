import streamlit as st
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

from google import genai

# ================== CONFIG ==================
load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

QDRANT_URL = "http://localhost:6335"

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄")
st.title("📄 PDF RAG Chatbot")

# ================== SESSION STATE ==================
if "ready" not in st.session_state:
    st.session_state.ready = False

if "collection_name" not in st.session_state:
    st.session_state.collection_name = None

# ================== PDF UPLOAD ==================
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    pdf_name = uploaded_file.name
    collection_name = pdf_name.replace(".pdf", "").lower().replace(" ", "_")
    st.session_state.collection_name = collection_name

    st.info(f"📂 Collection name: `{collection_name}`")

# ================== PREPARE PDF ==================
if uploaded_file and st.button("🚀 Prepare your PDF"):

    with st.spinner("Indexing PDF..."):

        # 1. Load PDF
        loader = PyPDFLoader("temp.pdf")
        docs = loader.load()

        # 2. Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=300
        )
        chunks = splitter.split_documents(docs)

        # 3. Embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # 4. Store in Qdrant (PDF-specific collection)
        QdrantVectorStore.from_documents(
            documents=chunks,
            url=QDRANT_URL,
            collection_name=st.session_state.collection_name,
            embedding=embeddings
        )

    st.success("✅ PDF indexed successfully")
    st.session_state.ready = True

# ================== CHAT SECTION ==================
if st.session_state.ready:

    st.divider()
    st.subheader("💬 Chat with your PDF")

    user_query = st.text_input("Ask a question from your PDF")

    if user_query:

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vector_store = QdrantVectorStore.from_existing_collection(
            url=QDRANT_URL,
            collection_name=st.session_state.collection_name,
            embedding=embeddings
        )

        results = vector_store.similarity_search(
            user_query,
            k=5
        )

        context = "\n\n".join(
            f"""
            Page Content:
            {r.page_content}

            Page Number: {r.metadata.get("page_label")}
            """
            for r in results
        )

        SYSTEM_PROMPT = f"""
You are a helpful AI assistant.
Answer ONLY from the given context.
Mention page numbers where relevant.

Context:
{context}
"""

        messages = [
            {"role": "user", "parts": [{"text": SYSTEM_PROMPT}]},
            {"role": "user", "parts": [{"text": user_query}]}
        ]

        response = client.models.generate_content(
            model="gemini-flash-latest",
            contents=messages
        )

        st.markdown("### 🤖 Answer")
        st.write(response.text)
