# Eleven Madison Park RAG Assistant

> An object-oriented LangChain RAG application that answers questions about Eleven Madison Park using local scraped website data, Chroma vector search, OpenAI embeddings, and a Gradio browser interface.

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)](https://www.langchain.com/)
[![OpenAI](https://img.shields.io/badge/OpenAI-Embeddings%20%2B%20LLM-412991?logo=openai&logoColor=white)](https://platform.openai.com/)
[![Chroma](https://img.shields.io/badge/Chroma-Vector%20Store-FF6B6B)](https://www.trychroma.com/)
[![Gradio](https://img.shields.io/badge/Gradio-UI-F97316?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Project](https://img.shields.io/badge/Project-OOP%20LangChain%20App-06b6d4)](#architecture)

---

## What Is This?

This project turns an old exploratory notebook into a real Python application.

The app uses **Retrieval-Augmented Generation**, usually called **RAG**, to answer questions from a specific text file instead of relying only on the model's general knowledge.

The knowledge source is:

```text
eleven_madison_park_data.txt
```

That file contains scraped website text about Eleven Madison Park. The application loads the file, splits it into smaller chunks, converts each chunk into an embedding, stores those embeddings in Chroma, retrieves the most relevant chunks for a user question, and asks an OpenAI chat model to answer using that retrieved context.

Unlike the original notebook, this version is organized as a proper OOP project with separate modules for configuration, document processing, vector store management, RAG orchestration, CLI usage, and the Gradio UI.

> **Important:** This project uses the OpenAI API. Your questions and retrieved context are sent to OpenAI when you ask the assistant a question. Your `.env` file is ignored by Git and should never be committed.

| File | Responsibility |
|---|---|
| `main.py` | Simple local entry point for CLI or Gradio app |
| `src/rag_app/config.py` | `RAGSettings` - loads `.env` values and validates configuration |
| `src/rag_app/document_processor.py` | `DocumentProcessor` - loads the text file and splits it into chunks |
| `src/rag_app/vector_store.py` | `VectorStoreManager` - creates, loads, and rebuilds the Chroma vector store |
| `src/rag_app/assistant.py` | `RAGAssistant` - retrieves relevant chunks and generates answers |
| `src/rag_app/cli.py` | Command-line interface for asking questions or launching the UI |
| `src/rag_app/ui.py` | Gradio browser interface |
| `testing.ipynb` | Original notebook version, kept for learning and comparison |
| `explenation.md` | Beginner-friendly explanation of the notebook flow |

---

## Application Modes

### Command-Line Q&A

Ask a question directly from the terminal:

```bash
python main.py --question "What kind of food does Eleven Madison Park serve?"
```

The app prints:

- the generated answer
- the source chunks or URLs used by the assistant

---

### Gradio Web App

Launch the browser UI:

```bash
python main.py --ui
```

Then open:

```text
http://127.0.0.1:7860
```

If port `7860` is busy:

```bash
python main.py --ui --port 7861
```

The web app gives you a textbox, example questions, an answer panel, and a sources panel.

---

## Feature List

### RAG Pipeline

- Loads local scraped restaurant data from `eleven_madison_park_data.txt`
- Splits large text into smaller LangChain `Document` chunks
- Uses chunk overlap to preserve context across split boundaries
- Converts chunks into OpenAI embedding vectors
- Stores embeddings and text chunks in a persistent Chroma vector database
- Retrieves the top `k` most relevant chunks for each user question
- Sends only the question and retrieved context to the LLM
- Returns both the answer and source references

### Object-Oriented Design

- `RAGSettings` centralizes all configuration
- `DocumentProcessor` owns file loading and text splitting
- `VectorStoreManager` owns Chroma setup and rebuild behavior
- `RAGAssistant` owns retrieval, prompt formatting, and answer generation
- CLI and UI are thin layers on top of the same assistant class
- Modules can be tested independently

### Configuration

- Uses `.env` for secrets and runtime settings
- Supports configurable OpenAI chat model
- Supports configurable OpenAI embedding model
- Supports configurable chunk size and chunk overlap
- Supports configurable retrieval count with `RAG_TOP_K`
- Supports configurable Chroma collection name and persist directory

### CLI

- Ask a single question from the terminal
- Rebuild the vector store with `--rebuild`
- Override the data file with `--data-file`
- Override retrieval count with `--top-k`
- Launch the web UI with `--ui`
- Choose host and port for Gradio

### Gradio UI

- Browser-based question-answering interface
- Example questions included
- Separate output areas for answer and sources
- Lazy assistant initialization: the RAG system is created when the first question is asked
- Uses the same `RAGAssistant` class as the CLI

---

## How It Works

1. **Environment loading.** `RAGSettings.from_env()` loads `.env`, reads `OPENAI_API_KEY`, model names, chunking settings, and Chroma settings.

2. **Document loading.** `DocumentProcessor` uses LangChain's `TextLoader` to read `eleven_madison_park_data.txt` into a LangChain `Document`.

3. **Text splitting.** `RecursiveCharacterTextSplitter` breaks the large document into smaller chunks. The default is `1000` characters per chunk with `150` characters of overlap.

4. **Embedding creation.** `VectorStoreManager` creates an `OpenAIEmbeddings` object and converts each chunk into a numeric vector that represents semantic meaning.

5. **Vector storage.** Chroma stores each text chunk, its metadata, and its embedding vector in `data/chroma/`.

6. **Retrieval.** When a user asks a question, Chroma performs similarity search and returns the chunks most similar in meaning to the question.

7. **Prompt construction.** `RAGAssistant` formats the retrieved chunks into context and combines that context with the user's question.

8. **Answer generation.** `ChatOpenAI` receives the question and context, then generates a concise answer with a sources line.

9. **Output.** The CLI prints the answer and sources. The Gradio app displays them in the browser.

---

## Architecture

```text
+-------------------------------------------------------------+
|                         main.py                             |
|                                                             |
|        python main.py --question "..."                      |
|        python main.py --ui                                  |
+-------------------------------+-----------------------------+
                                |
                                v
+-------------------------------------------------------------+
|                    src/rag_app/cli.py                       |
|                                                             |
|   Parses CLI flags, loads settings, launches CLI or UI       |
+---------------+-----------------------------+---------------+
                |                             |
                v                             v
+------------------------------+   +--------------------------+
|      RAGSettings             |   |        Gradio UI          |
|      config.py               |   |        ui.py              |
|                              |   |                          |
|  .env loading                |   |  Browser textbox          |
|  paths                       |   |  answer output            |
|  model settings              |   |  source output            |
|  chunk settings              |   |                          |
+--------------+---------------+   +------------+-------------+
               |                                |
               +----------------+---------------+
                                v
+-------------------------------------------------------------+
|                    RAGAssistant                             |
|                    assistant.py                             |
|                                                             |
|  Orchestrates retrieval, prompt formatting, and generation   |
+---------------+-----------------------------+---------------+
                |                             |
                v                             v
+------------------------------+   +--------------------------+
|     DocumentProcessor        |   |    VectorStoreManager    |
|     document_processor.py    |   |    vector_store.py       |
|                              |   |                          |
|  TextLoader                  |   |  OpenAIEmbeddings        |
|  Recursive splitter          |   |  Chroma                  |
|  Document chunks             |   |  Retriever               |
+--------------+---------------+   +------------+-------------+
               |                                |
               v                                v
     eleven_madison_park_data.txt       data/chroma/
                                        persistent vector DB
```

Here is the RAG flow from question to answer:

```mermaid
flowchart TD
    A["User question"] --> B["RAGAssistant.ask()"]
    B --> C["Retriever"]
    C --> D["Chroma similarity search"]
    D --> E["Top relevant document chunks"]
    E --> F["Prompt template"]
    F --> G["ChatOpenAI"]
    G --> H["Answer"]
    E --> I["Source list"]
    H --> J["CLI or Gradio output"]
    I --> J
```

---

## Project Structure

```text
RAG_Built_With_Langchain/
|
|-- main.py                          # Local entry point
|-- README.md                        # Project documentation
|-- requirements.txt                 # Runtime dependencies
|-- pyproject.toml                   # Package metadata and console script
|-- .env.example                     # Example environment variables
|-- .gitignore                       # Ignores .env, venv, generated DB files
|
|-- eleven_madison_park_data.txt     # Local knowledge source
|-- testing.ipynb                    # Original notebook
|-- explenation.md                   # Beginner notebook explanation
|
|-- src/
|   `-- rag_app/
|       |-- __init__.py
|       |-- __main__.py
|       |-- config.py                # RAGSettings
|       |-- document_processor.py    # Text loading and chunking
|       |-- vector_store.py          # Chroma setup and persistence
|       |-- assistant.py             # RAGAssistant and RAGResponse
|       |-- cli.py                   # Command-line interface
|       `-- ui.py                    # Gradio interface
|
`-- data/
    `-- chroma/                      # Generated vector database, ignored by Git
```

---

## Getting Started

### Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.11+ | Project was built with Python 3.11 |
| OpenAI API key | Required for embeddings and answer generation |
| Internet access | Required when calling OpenAI |
| `eleven_madison_park_data.txt` | Included as the default local knowledge source |

### 1 - Clone the repository

```bash
git clone https://github.com/Mohamad-Hachem/RAG_Built_With_Langchain.git
cd RAG_Built_With_Langchain
```

### 2 - Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3 - Install dependencies

```bash
pip install -r requirements.txt
```

### 4 - Configure environment variables

Create a `.env` file from the example:

```bash
cp .env.example .env
```

On Windows PowerShell, if `cp` is not available:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and add your real OpenAI key:

```env
OPENAI_API_KEY=your_real_openai_api_key_here
```

The `.env` file is ignored by Git.

### 5 - Ask a question

```bash
python main.py --question "What kind of food does Eleven Madison Park serve?"
```

### 6 - Launch the web app

```bash
python main.py --ui
```

Open:

```text
http://127.0.0.1:7860
```

---

## Usage

### Ask a single question

```bash
python main.py --question "What are the different menu options and prices?"
```

### Rebuild the vector database

Use this when you change `eleven_madison_park_data.txt` or want a clean index:

```bash
python main.py --question "Who is the chef?" --rebuild
```

### Retrieve more chunks

```bash
python main.py --question "What is Magic Farms?" --top-k 5
```

### Use a different data file

```bash
python main.py --question "What is this document about?" --data-file path/to/your_file.txt
```

### Run the Gradio UI on another port

```bash
python main.py --ui --port 7861
```

### Install as an editable package

```bash
pip install -e .
```

Then use the console command:

```bash
rag-elevenmadison --question "What is Magic Farms?"
rag-elevenmadison --ui
```

---

## Configuration

The app reads these values from `.env`.

```env
OPENAI_API_KEY=your_openai_api_key_here

OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_TEMPERATURE=0.2

RAG_DATA_FILE=eleven_madison_park_data.txt
RAG_CHUNK_SIZE=1000
RAG_CHUNK_OVERLAP=150
RAG_TOP_K=3

CHROMA_COLLECTION_NAME=eleven_madison_park
CHROMA_PERSIST_DIRECTORY=data/chroma
```

| Setting | Meaning |
|---|---|
| `OPENAI_API_KEY` | Your OpenAI API key |
| `OPENAI_MODEL` | Chat model used to generate answers |
| `OPENAI_EMBEDDING_MODEL` | Embedding model used to vectorize document chunks |
| `OPENAI_TEMPERATURE` | Lower values make answers more deterministic |
| `RAG_DATA_FILE` | Text file used as the knowledge source |
| `RAG_CHUNK_SIZE` | Approximate size of each text chunk |
| `RAG_CHUNK_OVERLAP` | Repeated characters between neighboring chunks |
| `RAG_TOP_K` | Number of chunks retrieved per question |
| `CHROMA_COLLECTION_NAME` | Chroma collection name |
| `CHROMA_PERSIST_DIRECTORY` | Where Chroma stores generated vector files |

---

## Key Design Decisions

| Choice | Reason |
|---|---|
| OOP structure instead of notebook-only code | Makes the project easier to test, reuse, document, and publish on GitHub |
| `src/` package layout | Keeps application code separate from notebooks, data, and docs |
| Chroma persistence | Avoids rebuilding embeddings every time the app starts |
| OpenAI embeddings | Strong semantic retrieval with a simple LangChain integration |
| `ChatOpenAI` instead of legacy completion model | Better fit for modern chat-style RAG prompts |
| Low default temperature | RAG answers should be factual, not overly creative |
| CLI and UI use the same `RAGAssistant` | Prevents duplicated logic between terminal and browser workflows |
| `.env.example` committed, `.env` ignored | Shows required settings without exposing secrets |
| `--rebuild` flag | Gives explicit control over when the vector database is regenerated |

---

## Tech Stack

| Layer | Library / Tool | Role |
|---|---|---|
| Application language | Python 3.11 | Main runtime |
| RAG framework | LangChain | Document loading, splitting, prompts, model wrappers |
| Embeddings | OpenAI Embeddings | Converts text chunks into semantic vectors |
| LLM | OpenAI Chat model | Generates final answers from retrieved context |
| Vector database | Chroma | Stores embeddings and performs similarity search |
| UI | Gradio | Browser-based interface |
| Environment config | python-dotenv | Loads `.env` variables |
| Packaging | setuptools / `pyproject.toml` | Editable install and console command |

---

## Limitations

- **OpenAI API required** - this app is not fully local; embeddings and answers use OpenAI services.
- **API cost** - rebuilding the vector store calls the embedding model for your chunks, and each question calls the chat model.
- **Small knowledge source** - the default dataset is one text file scraped from one restaurant website.
- **Source extraction is best-effort** - the app extracts source URLs from text patterns inside the scraped file and metadata.
- **No authentication in Gradio** - the local UI is intended for development and demos, not public production hosting.
- **Answers depend on retrieved context** - if the relevant chunk is not retrieved, the model may not answer correctly.
- **Generated vector database is local** - `data/chroma/` is ignored by Git and must be rebuilt or regenerated on another machine.

---

## Future Improvements

- **Add screenshots** - include images of the CLI and Gradio UI under `application_screenshots/`.
- **Add tests** - unit tests for `DocumentProcessor`, `VectorStoreManager`, and source extraction.
- **Add evaluation questions** - create a small benchmark of expected Q&A pairs for regression testing.
- **Improve source citations** - parse the scraped file into cleaner per-URL documents before chunking.
- **Add streaming responses** - stream partial answers into the Gradio UI.
- **Add FastAPI endpoint** - expose `RAGAssistant` through a REST API.
- **Support multiple files** - load a folder of documents instead of one text file.
- **Support PDF and web loaders** - add document loader options beyond plain text.
- **Add Dockerfile** - make deployment and environment setup reproducible.
- **Add GitHub Actions** - run import, formatting, and unit checks on each push.

---

## License

MIT. Use it, extend it, and build on it.
