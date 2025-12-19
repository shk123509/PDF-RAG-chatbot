from langchain.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from google import genai
import os
from dotenv import load_dotenv


load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# User se PDF ka path lena
pdf_path = input("Enter PDF file path: ")

# Loader
loader = PyPDFLoader(pdf_path)

# Load PDF
doc = loader.load()

print(len(doc))

# chunking 

text_split = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=300
)

texts = text_split.split_text(doc)

# Embedding in chunks

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Stores dataBase 

vector_store = QdrantVectorStore(
    documents=text_split,
    url="http://localhost:6335",
    collection_name="CAT",
    embedding=embeddings,
    batch_size=5
)

print("Indexing completes.....")