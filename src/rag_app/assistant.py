from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from rag_app.config import RAGSettings
from rag_app.document_processor import DocumentProcessor
from rag_app.vector_store import VectorStoreManager


SOURCE_PATTERN = re.compile(r"^Source:\s*(https?://\S+)", re.MULTILINE)


@dataclass(frozen=True)
class RAGResponse:
    question: str
    answer: str
    sources: list[str]
    source_documents: list[Document]


class RAGAssistant:
    """High-level object that answers questions using retrieval over local data."""

    def __init__(self, settings: RAGSettings, vector_store: Chroma) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": self.settings.top_k}
        )
        self.llm = ChatOpenAI(
            model=self.settings.llm_model,
            temperature=self.settings.temperature,
            api_key=self.settings.openai_api_key,
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a careful restaurant information assistant. "
                    "Answer only from the provided context. If the context does "
                    "not contain the answer, say that you do not know from the "
                    "available documents. Keep answers concise and cite sources "
                    "using the source names or URLs in the context.",
                ),
                (
                    "human",
                    "Question:\n{question}\n\n"
                    "Context from retrieved documents:\n{context}\n\n"
                    "Answer with a short response followed by a 'Sources:' line.",
                ),
            ]
        )
        self.chain = self.prompt | self.llm | StrOutputParser()

    @classmethod
    def from_settings(
        cls, settings: RAGSettings | None = None, rebuild: bool = False
    ) -> "RAGAssistant":
        settings = settings or RAGSettings.from_env()
        documents = DocumentProcessor(settings).load_and_split()
        vector_store = VectorStoreManager(settings).get_or_create(
            documents=documents,
            rebuild=rebuild,
        )
        return cls(settings=settings, vector_store=vector_store)

    def ask(self, question: str) -> RAGResponse:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        source_documents = self.retriever.invoke(question)
        context = self._format_documents(source_documents)
        answer = self.chain.invoke({"question": question, "context": context}).strip()
        sources = self._collect_sources(source_documents)

        return RAGResponse(
            question=question,
            answer=answer,
            sources=sources,
            source_documents=source_documents,
        )

    def search(self, query: str, k: int | None = None) -> list[Document]:
        return self.vector_store.similarity_search(query, k=k or self.settings.top_k)

    @staticmethod
    def _format_documents(documents: list[Document]) -> str:
        formatted_documents = []
        for index, document in enumerate(documents, start=1):
            sources = RAGAssistant._extract_sources(document)
            source_text = ", ".join(sources) if sources else "Unknown source"
            formatted_documents.append(
                f"[Document {index}]\n"
                f"Source: {source_text}\n"
                f"Content:\n{document.page_content.strip()}"
            )
        return "\n\n".join(formatted_documents)

    @staticmethod
    def _collect_sources(documents: list[Document]) -> list[str]:
        sources: list[str] = []
        for document in documents:
            for source in RAGAssistant._extract_sources(document):
                if source not in sources:
                    sources.append(source)
        return sources

    @staticmethod
    def _extract_sources(document: Document) -> list[str]:
        sources: list[str] = []

        metadata_source = document.metadata.get("source")
        if metadata_source:
            sources.append(str(metadata_source))

        for match in SOURCE_PATTERN.finditer(document.page_content):
            source = match.group(1).rstrip(").,")
            if source not in sources:
                sources.append(source)

        return sources
