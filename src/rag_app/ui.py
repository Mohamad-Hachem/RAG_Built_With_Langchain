from __future__ import annotations

import gradio as gr

from rag_app.assistant import RAGAssistant
from rag_app.config import RAGSettings


def build_interface(
    settings: RAGSettings | None = None,
    rebuild: bool = False,
) -> gr.Blocks:
    settings = settings or RAGSettings.from_env()
    assistant_cache: dict[str, RAGAssistant | None] = {"assistant": None}

    def get_assistant() -> RAGAssistant:
        if assistant_cache["assistant"] is None:
            assistant_cache["assistant"] = RAGAssistant.from_settings(
                settings=settings,
                rebuild=rebuild,
            )
        return assistant_cache["assistant"]

    def answer_question(question: str) -> tuple[str, str]:
        if not question or not question.strip():
            return "Please enter a question.", ""

        try:
            response = get_assistant().ask(question)
            sources = "\n".join(response.sources) if response.sources else "No source found."
            return response.answer, sources
        except Exception as exc:
            return f"Error: {exc}", "Check your .env file and application logs."

    with gr.Blocks(title="Eleven Madison Park RAG Assistant") as demo:
        gr.Markdown("# Eleven Madison Park RAG Assistant")
        gr.Markdown(
            "Ask questions about the restaurant using the local scraped website data."
        )

        question_input = gr.Textbox(
            label="Question",
            placeholder="What are the different menu options and prices?",
            lines=2,
        )

        with gr.Row():
            answer_output = gr.Textbox(label="Answer", lines=8, interactive=False)
            sources_output = gr.Textbox(label="Sources", lines=8, interactive=False)

        with gr.Row():
            submit_button = gr.Button("Ask Question", variant="primary")
            clear_button = gr.ClearButton(
                components=[question_input, answer_output, sources_output],
                value="Clear",
            )

        gr.Examples(
            examples=[
                "What kind of food does Eleven Madison Park serve?",
                "What are the different menu options and prices?",
                "Who is the chef?",
                "What is Magic Farms?",
            ],
            inputs=question_input,
        )

        submit_button.click(
            fn=answer_question,
            inputs=question_input,
            outputs=[answer_output, sources_output],
        )

    return demo


def launch_app(
    settings: RAGSettings | None = None,
    rebuild: bool = False,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
) -> None:
    demo = build_interface(settings=settings, rebuild=rebuild)
    demo.launch(server_name=server_name, server_port=server_port, share=share)


if __name__ == "__main__":
    launch_app()
