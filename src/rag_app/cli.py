from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from rag_app.assistant import RAGAssistant
from rag_app.config import RAGSettings
from rag_app.ui import launch_app


def _resolve_path(path: str, project_root: Path) -> Path:
    resolved = Path(path)
    if resolved.is_absolute():
        return resolved
    return project_root / resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Eleven Madison Park LangChain RAG application."
    )
    parser.add_argument(
        "-q",
        "--question",
        help="Ask one question from the command line.",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch the Gradio web interface.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and rebuild the local Chroma vector store.",
    )
    parser.add_argument(
        "--data-file",
        help="Path to the text file used as the knowledge source.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        help="Number of chunks to retrieve for each question.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host for the Gradio app.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port for the Gradio app.",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio link.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = RAGSettings.from_env()

    if args.data_file:
        settings = replace(
            settings,
            data_file=_resolve_path(args.data_file, settings.project_root),
        )

    if args.top_k:
        settings = replace(settings, top_k=args.top_k)

    if args.ui:
        launch_app(
            settings=settings,
            rebuild=args.rebuild,
            server_name=args.host,
            server_port=args.port,
            share=args.share,
        )
        return 0

    if not args.question:
        parser.print_help()
        return 0

    assistant = RAGAssistant.from_settings(settings=settings, rebuild=args.rebuild)
    response = assistant.ask(args.question)

    print("\nAnswer:")
    print(response.answer)

    print("\nSources:")
    if response.sources:
        for source in response.sources:
            print(f"- {source}")
    else:
        print("- No source found.")

    return 0
