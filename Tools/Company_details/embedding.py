from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
import os


class Embedder:
    def __init__(self, model="text-embedding-3-small"):
        self.embeddings = OpenAIEmbeddings(model=model,openai_api_key=os.getenv("OPENAI_API_KEY"),)

    def create_vectorstore(self, documents):
        return FAISS.from_documents(documents=documents,embedding=self.embeddings,)

    def save(self, vectorstore, path: str):
        vectorstore.save_local(path)

    def load(self, path: str):
        return FAISS.load_local(path,self.embeddings,allow_dangerous_deserialization=True,)
