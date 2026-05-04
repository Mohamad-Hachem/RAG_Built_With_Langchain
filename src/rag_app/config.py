from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    return float(value)


@dataclass(frozen=True)
class RAGSettings:
    project_root: Path
    data_file: Path
    persist_directory: Path
    collection_name: str
    openai_api_key: str | None
    llm_model: str
    embedding_model: str
    temperature: float
    chunk_size: int
    chunk_overlap: int
    top_k: int

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "RAGSettings":
        env_path = Path(env_file) if env_file else PROJECT_ROOT / ".env"
        load_dotenv(env_path)

        return cls(
            project_root=PROJECT_ROOT,
            data_file=_resolve_project_path(
                os.getenv("RAG_DATA_FILE", "eleven_madison_park_data.txt")
            ),
            persist_directory=_resolve_project_path(
                os.getenv("CHROMA_PERSIST_DIRECTORY", "data/chroma")
            ),
            collection_name=os.getenv(
                "CHROMA_COLLECTION_NAME", "eleven_madison_park"
            ),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            llm_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            embedding_model=os.getenv(
                "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
            ),
            temperature=_env_float("OPENAI_TEMPERATURE", 0.2),
            chunk_size=_env_int("RAG_CHUNK_SIZE", 1000),
            chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", 150),
            top_k=_env_int("RAG_TOP_K", 3),
        )

    def validate(self, require_openai_key: bool = True) -> None:
        if not self.data_file.exists():
            raise FileNotFoundError(
                f"Data file not found: {self.data_file}. "
                "Set RAG_DATA_FILE in .env or place the data file in the project root."
            )

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE.")

        if self.top_k <= 0:
            raise ValueError("RAG_TOP_K must be greater than 0.")

        if require_openai_key and not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Add it to a .env file or your shell "
                "environment before asking questions or building the vector store."
            )
