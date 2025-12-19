from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from google import genai
import os
from dotenv import load_dotenv


load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vector_store = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6335",
    collection_name="CAT",
    embedding=embeddings,
)

query = input("> ")


serch_result = vector_store.similarity_search(
    query=query
)


context = "\n\n\n".join([f"Page Content: {result.page_content}\nPage Number: {result.metadata['page_label']}\nFile Location: {result.metadata['source']}" for result in serch_result])

SYSTEM_PROMPT = f"""
    You are a helpfull AI Assistant who asnweres user query based on the available context
    retrieved from a PDF file along with page_contents and page number.

    You should only ans the user based on the following context and navigate the user
    to open the right page number to know more.

    Context:
    {context}
"""


message = [
    {"role" : "user", "parts": [{"text": SYSTEM_PROMPT}]}
]

message.append({"role" : "user", "parts": [{"text": query}]})

while True:
    response = client.models.generate_content(
    model="gemini-flash-latest",
        contents=message
    )

    message.append({"role" : "model", "parts" : [{"text" : response.text}]})

    print(f"🤖 : {response.text}")


    if not response.text:
      print("🤖 : (empty response, stopping)")
    break

    
