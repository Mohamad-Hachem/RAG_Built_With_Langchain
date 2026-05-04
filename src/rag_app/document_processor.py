from __future__ import annotations

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_app.config import RAGSettings


class DocumentProcessor:
    """Loads the source text file and splits it into searchable chunks."""

    def __init__(self, settings: RAGSettings, encoding: str = "utf-8") -> None:
        self.settings = settings
        self.encoding = encoding

    def load_documents(self) -> list[Document]:
        self.settings.validate(require_openai_key=False)
        loader = TextLoader(str(self.settings.data_file), encoding=self.encoding)
        return loader.load()

    def split_documents(self, raw_documents: list[Document]) -> list[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        documents = splitter.split_documents(raw_documents)
        if not documents:
            raise ValueError(
                "No chunks were created. Check the input file and splitter settings."
            )
        return documents

    def load_and_split(self) -> list[Document]:
        raw_documents = self.load_documents()
        return self.split_documents(raw_documents)
