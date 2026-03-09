from langchain_community.document_loaders import RecursiveUrlLoader
from bs4 import BeautifulSoup
from typing import List


class WebsiteData:
    def __init__(self, urls: List[str], max_depth: int = 2):
        self.urls = urls
        self.max_depth = max_depth
    @staticmethod
    def clean_html(html):
        soup = BeautifulSoup(html, "html.parser")
        return soup.get_text(separator=" ", strip=True)
    def url_loader(self):
        all_docs = []
        for url in self.urls:
            try:
                loader = RecursiveUrlLoader(url=url,max_depth=self.max_depth,extractor=self.clean_html,)
                docs = loader.load()
                all_docs.extend(docs)
            except Exception as e:
                print(f"Failed to load {url}: {e}")
        return all_docs

if __name__ == "__main__":
    docs = WebsiteData(["https://tan45tech.com"]).url_loader()

    print(f"Total pages extracted: {len(docs)}")
    print(docs)
    # for doc in docs:
    #     print(doc.metadata.get("source"))
