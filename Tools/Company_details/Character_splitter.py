from langchain_text_splitters import RecursiveCharacterTextSplitter
from Company_details.Data_extraction import WebsiteData
from typing import List


class Splitter:
    def __init__(self,urls: List[str],chunk_size: int = 1000,chunk_overlap: int = 200,):
        self.urls = urls
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def recursive_splitter(self):
        loader = WebsiteData(self.urls)
        documents = loader.url_loader()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        split_docs = splitter.split_documents(documents)
        return split_docs
