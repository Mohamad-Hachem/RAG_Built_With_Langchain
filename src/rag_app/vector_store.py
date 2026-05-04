from __future__ import annotations

import shutil

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from rag_app.config import RAGSettings


class VectorStoreManager:
    """Creates or loads the Chroma vector store used by the retriever."""

    def __init__(self, settings: RAGSettings) -> None:
        self.settings = settings
        self.settings.validate(require_openai_key=True)
        self.embeddings = OpenAIEmbeddings(
            model=self.settings.embedding_model,
            api_key=self.settings.openai_api_key,
        )

    def load_vector_store(self) -> Chroma:
        self.settings.persist_directory.mkdir(parents=True, exist_ok=True)
        return Chroma(
            collection_name=self.settings.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.settings.persist_directory),
        )

    def get_or_create(
        self, documents: list[Document], rebuild: bool = False
    ) -> Chroma:
        if rebuild and self.settings.persist_directory.exists():
            shutil.rmtree(self.settings.persist_directory)

        vector_store = self.load_vector_store()
        if self.count(vector_store) == 0:
            ids = [
                f"{self.settings.collection_name}-{index}"
                for index in range(len(documents))
            ]
            vector_store.add_documents(documents=documents, ids=ids)

        return vector_store

    @staticmethod
    def count(vector_store: Chroma) -> int:
        collection = getattr(vector_store, "_collection", None)
        if collection is not None and hasattr(collection, "count"):
            return collection.count()

        stored = vector_store.get()
        return len(stored.get("ids", []))
