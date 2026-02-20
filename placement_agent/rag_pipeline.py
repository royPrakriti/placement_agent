import os
from dotenv import load_dotenv
from chromadb import HttpClient

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.core.node_parser import SentenceSplitter

load_dotenv()

# ---------- LLM ----------
llm = OpenAILike(
    api_key=os.getenv("GROQ_API_KEY"),
    api_base="https://api.groq.com/openai/v1",
    model="llama-3.3-70b-versatile",
    is_chat_model=True,   # ⭐ CRITICAL LINE
    temperature=0.2,
)
# ---------- Embeddings ----------
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# ---------- Chroma ----------
chroma_client = HttpClient(host="localhost", port=8000)
collection = chroma_client.get_or_create_collection("placement_docs")

vector_store = ChromaVectorStore(chroma_collection=collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# ---------- Chunking ----------
splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=100)

# ---------- Safe loader ----------
def load_documents():
    docs = SimpleDirectoryReader("data").load_data()
    return docs

# ---------- Index builder ----------
def get_index():
    if collection.count() > 0:
        print("✅ Using existing index")
        return VectorStoreIndex.from_vector_store(
            vector_store, embed_model=embed_model
        )

    documents = load_documents()
    if not documents:
        print("⚠️ No documents found")
        return None

    print("🔧 Creating index (one time)")
    return VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        transformations=[splitter],
    )

# ---------- Query engine ----------
def get_query_engine():
    index = get_index()
    if index is None:
        return None
    return index.as_query_engine(
        llm=llm,
        similarity_top_k=3
    )