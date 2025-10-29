"""
backend.py - PDF RAG Chatbot Backend
Handles document processing, vector store, and query logic
"""

import os
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any
from dotenv import load_dotenv

from langsmith import traceable
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

import warnings
warnings.filterwarnings("ignore")

# Configuration
load_dotenv()
os.environ['LANGCHAIN_PROJECT'] = 'RBI-NBFC-Chatbot'

PDF_PATH = "106MDNBFCS1910202343073E3EF57A4916AA5042911CD8D562.pdf"
INDEX_ROOT = Path(".indices")
INDEX_ROOT.mkdir(exist_ok=True)

# Global variables
_vectorstore = None
_chain = None


# ==================== Helper Functions ====================

@traceable(name="load_pdf")
def load_pdf(path: str):
    """Load PDF document"""
    return PyPDFLoader(path).load()


@traceable(name="split_documents")
def split_documents(docs, chunk_size=1000, chunk_overlap=100):
    """Split documents into chunks"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(docs)


@traceable(name="build_vectorstore")
def build_vectorstore(splits, embed_model_name: str):
    """Create FAISS vector store from document chunks"""
    emb = GoogleGenerativeAIEmbeddings(model=embed_model_name)
    return FAISS.from_documents(splits, emb)


def _file_fingerprint(path: str) -> dict:
    """Generate file fingerprint for caching"""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return {
        "sha256": h.hexdigest(), 
        "size": p.stat().st_size, 
        "mtime": int(p.stat().st_mtime)
    }


def _index_key(pdf_path: str, chunk_size: int, chunk_overlap: int, embed_model_name: str) -> str:
    """Generate unique key for index caching"""
    meta = {
        "pdf_fingerprint": _file_fingerprint(pdf_path),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": embed_model_name,
        "format": "v1",
    }
    return hashlib.sha256(json.dumps(meta, sort_keys=True).encode("utf-8")).hexdigest()


@traceable(name="load_index", tags=["index"])
def load_index_run(index_dir: Path, embed_model_name: str):
    """Load existing vector store index"""
    emb = GoogleGenerativeAIEmbeddings(model=embed_model_name)
    return FAISS.load_local(
        str(index_dir),
        emb,
        allow_dangerous_deserialization=True
    )


@traceable(name="build_index", tags=["index"])
def build_index_run(pdf_path: str, index_dir: Path, chunk_size: int, 
                   chunk_overlap: int, embed_model_name: str):
    """Build new vector store index"""
    docs = load_pdf(pdf_path)
    splits = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    vs = build_vectorstore(splits, embed_model_name)
    
    index_dir.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(index_dir))
    
    (index_dir / "meta.json").write_text(json.dumps({
        "pdf_path": os.path.abspath(pdf_path),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": embed_model_name,
    }, indent=2))
    
    return vs


def load_or_build_index(
    pdf_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
    embed_model_name: str = "models/gemini-embedding-001",
    force_rebuild: bool = False,
):
    """Load cached index or build new one"""
    key = _index_key(pdf_path, chunk_size, chunk_overlap, embed_model_name)
    index_dir = INDEX_ROOT / key
    cache_hit = index_dir.exists() and not force_rebuild
    
    if cache_hit:
        print("📦 Loading cached index...")
        return load_index_run(index_dir, embed_model_name)
    else:
        print("🔨 Building new index...")
        return build_index_run(pdf_path, index_dir, chunk_size, chunk_overlap, embed_model_name)


# ==================== RAG Chain Setup ====================

# def format_docs(docs):
#     """Format retrieved documents for context"""
#     return "\n\n".join(f"[Document {i+1}]\n{d.page_content}" for i, d in enumerate(docs))

def format_docs(docs):
    """Format retrieved documents for context, including page numbers."""
    return "\n\n".join(
        f"[Source from Page: {doc.metadata.get('page', 'N/A') + 1}]\n{doc.page_content}"
        for doc in docs
    )


def initialize_chatbot(
    pdf_path: str = PDF_PATH,
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
    embed_model_name: str = "models/gemini-embedding-001",
    force_rebuild: bool = False
):
    """Initialize the RAG chatbot with vector store and chain"""
    global _vectorstore, _chain
    
    print("🚀 Initializing RBI NBFC Chatbot...")
    
    # Load or build vector store
    _vectorstore = load_or_build_index(
        pdf_path=pdf_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embed_model_name=embed_model_name,
        force_rebuild=force_rebuild,
    )
    
    # Setup retriever
    retriever = _vectorstore.as_retriever(
        search_type="mmr", 
        search_kwargs={"k": 5, "lambda_mult": 1}
    )
    
    # Setup LLM
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0)
    
    # Setup prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert assistant on RBI's Master Direction on Non-Banking Financial Companies (NBFCs).

Your role:
- Answer questions ONLY based on the provided context from the official RBI document.
- Be precise, clear, and cite the relevant page number (e.g., [Source from Page: 15]) for the information you provide.
- If the answer is not in the context, clearly state: "I don't have this information in the provided RBI document."
- Use professional but accessible language.
- For regulatory definitions or requirements, be exact and comprehensive.

Context documents are provided below."""),
        ("human", "Question: {question}\n\nContext:\n{context}")
    ])
    
    # Build chain
    parallel = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    })
    
    _chain = parallel | prompt | llm | StrOutputParser()
    
    print("✅ Chatbot initialized successfully!")
    return _chain


@traceable(name="query_chatbot")
def query_chatbot(question: str) -> str:
    """Query the chatbot with a question"""
    global _chain
    
    if _chain is None:
        raise ValueError("Chatbot not initialized. Call initialize_chatbot() first.")
    
    return _chain.invoke(
        question,
        config={
            "run_name": "rag_query",
            "tags": ["qa"],
            "metadata": {"k": 4}
        }
    )


@traceable(name="stream_chatbot")
def stream_chatbot(question: str):
    """Stream chatbot response token by token"""
    global _chain
    
    if _chain is None:
        raise ValueError("Chatbot not initialized. Call initialize_chatbot() first.")
    
    for chunk in _chain.stream(
        question,
        config={
            "run_name": "rag_query_stream",
            "tags": ["qa", "stream"],
            "metadata": {"k": 4}
        }
    ):
        yield chunk



def get_rag_response_with_context(question: str) -> Dict[str, Any]:
    """
    Query the chatbot and return the answer along with the retrieved context.
    This is primarily for evaluation purposes.
    """
    global _vectorstore, _chain
    if _vectorstore is None or _chain is None:
        raise ValueError("Chatbot not initialized. Call initialize_chatbot() first.")

    # Manually retrieve context
    retriever = _vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "lambda_mult": 1}
    )
    retrieved_docs = retriever.invoke(question)

    # Get the final answer using the full chain
    answer = _chain.invoke(question)

    return {
        "answer": answer,
        "context": retrieved_docs  # Return the raw Document objects
    }


def get_retriever_docs(question: str, k: int = 4) -> List[Dict[str, Any]]:
    """Get retrieved documents for a question (for debugging/transparency)"""
    global _vectorstore
    
    if _vectorstore is None:
        raise ValueError("Vector store not initialized.")
    
    docs = _vectorstore.similarity_search(question, k=k)
    return [
        {
            "content": doc.page_content,
            "metadata": doc.metadata,
        }
        for doc in docs
    ]


# ==================== Conversation History Management ====================

class ConversationManager:
    """Manages conversation history for multiple threads"""
    
    def __init__(self):
        self.conversations = {}
    
    def add_message(self, thread_id: str, role: str, content: str):
        """Add a message to a conversation thread"""
        if thread_id not in self.conversations:
            self.conversations[thread_id] = []
        
        self.conversations[thread_id].append({
            "role": role,
            "content": content
        })
    
    def get_conversation(self, thread_id: str) -> List[Dict[str, str]]:
        """Get conversation history for a thread"""
        return self.conversations.get(thread_id, [])
    
    def clear_conversation(self, thread_id: str):
        """Clear a conversation thread"""
        if thread_id in self.conversations:
            self.conversations[thread_id] = []
    
    def get_all_threads(self) -> List[str]:
        """Get all conversation thread IDs"""
        return list(self.conversations.keys())


# Global conversation manager
conversation_manager = ConversationManager()


# ==================== Main Execution ====================

if __name__ == "__main__":
    # Test the backend
    initialize_chatbot()
    
    test_questions = [
        "What is an NBFC?",
        "What are the capital requirements for NBFCs?",
        "What are the different categories of NBFCs?"
    ]
    
    print("\n" + "="*60)
    print("Testing RAG Chatbot")
    print("="*60)
    
    for q in test_questions:
        print(f"\n❓ Q: {q}")
        answer = query_chatbot(q)
        print(f"💡 A: {answer}\n")
        print("-"*60)