import os
from functools import lru_cache
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

os.environ["USER_AGENT"] = "Tan45-Agentic-Chatbot"

FAISS_PATH = "faiss_index"
URLS = ["https://tan45tech.com"]


@lru_cache(maxsize=1)
def _get_embeddings():
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )


@lru_cache(maxsize=1)
def _get_vectorstore():
    embeddings = _get_embeddings()

    if os.path.exists(FAISS_PATH):
        return FAISS.load_local(
            FAISS_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )

    loader = WebBaseLoader(URLS)
    raw_docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )
    docs = splitter.split_documents(raw_docs)

    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(FAISS_PATH)
    return vectorstore


@tool
def company_rag_search(question: str) -> str:
    """
    Search the TAN45 Tech company knowledge base (FAISS vector store)
    and return relevant passages that answer the given question.
    """
    vectorstore = _get_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 6, "fetch_k": 30, "lambda_mult": 0.6}
    )

    docs = retriever.invoke(question)

    passages = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "TAN45 Tech Website")
        passages.append(f"[Chunk {i}] Source: {source}\n{doc.page_content}")

    return "\n\n".join(passages) if passages else "No company information found."
