# AI Learning Projects

A collection of Python examples demonstrating modern generative AI, LangChain, LangGraph, RAG, embeddings, agents, memory, and prompt engineering concepts.

## Features and Topics Covered

| Area | Script | Description |
|---|---|---|
| LLM chat agent | `agent.py` | Interactive LangChain agent using Groq, conversation history, a weather tool, and Tavily web search. |
| Direct chat completion | `chatbot.py` | Streaming Groq/OpenAI-compatible chat with token counting, message trimming, periodic summarization, and usage reporting. |
| Persistent agent memory | `checkpointers.py` | LangGraph PostgreSQL checkpointing with thread-based sessions, session switching, state history, and summarization middleware. |
| Semantic embeddings | `embeddings.py` | Sentence embeddings and top-k cosine semantic search using Sentence Transformers. |
| StateGraph workflows | `graph.py` | Conditional LangGraph workflow that drafts and reviews text across multiple revision cycles. |
| Retrieval-Augmented Generation | `rag.py` | PDF loading, document chunking, vector storage, similarity search, source-grounded answers, citations, and cosine retrieval scores. |
| Zero-shot classification | `sentiment_analysis.py` | Classification with a Hugging Face natural-language-inference model using custom candidate labels. |
| Multi-agent delegation | `multiagent.py` | Main router agent that delegates fruit and vegetable questions to specialist agents and tools. |
| Structured output | `prompt_template.py` | Pydantic-based JSON Schema output for extracting structured person and company data. |
| Vector database | `chroma_db/` | Persisted Chroma data used by the RAG example. |
| RAG source document | `symptoms.pdf` | Medical symptoms PDF indexed and searched by `rag.py`. |

## Architecture Overview

- **Groq-hosted models:** Used for conversational and structured generation through LangChain or the OpenAI-compatible API.
- **LangChain agents:** Combine language models with tools and system instructions.
- **LangGraph:** Models agent and workflow state with typed state, nodes, edges, checkpoints, and conditional routing.
- **PostgreSQL checkpointing:** Preserves conversation state by `thread_id` across invocations.
- **RAG pipeline:** PDF → text chunks → embeddings → Chroma vector store → similarity retrieval → source-grounded LLM response.
- **Hugging Face:** Provides local embedding and zero-shot classification models.
- **Pydantic:** Defines and validates structured model output.

## Requirements

- Python 3.10 or newer
- A Groq API key
- A Tavily API key for `agent.py`
- PostgreSQL for `checkpointers.py`
- Internet access for Hugging Face models and hosted APIs on first use
- Sufficient disk space for model downloads

Dependencies are listed in `requirements.txt`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
HF_TOKEN=your_hugging_face_token
Database_URL=postgresql://user:password@localhost:5432/database
```

`HF_TOKEN` is optional for public models, but it may be useful for authenticated Hugging Face access. `Database_URL` is required only for the PostgreSQL checkpoint example.

## Running the Examples

Use the virtual environment before running any script:

```bash
source .venv/bin/activate
```

Run an example:

```bash
python agent.py
python chatbot.py
python embeddings.py
python graph.py
python multiagent.py
python prompt_template.py
python sentiment_analysis.py
python rag.py
python checkpointers.py
```

`agent.py`, `chatbot.py`, `checkpointers.py`, and `rag.py` are interactive command-line programs.

## Example Details

### Tool-Using Agent

`agent.py` maintains chat history, uses a weather function, and invokes Tavily search when the model determines that external information is needed.

### Memory and Summarization

`chatbot.py` trims old messages and summarizes earlier conversation content every five iterations. `checkpointers.py` additionally persists complete state in PostgreSQL and supports separate conversation threads.

### Semantic Search

`embeddings.py` encodes sentences and a query with `all-MiniLM-L6-v2`, then ranks the sentences using cosine similarity.

### LangGraph Draft Workflow

`graph.py` performs a draft-review loop. It increases the revision count after each draft and stops after a configured score or three revisions.

### Medical RAG

`rag.py` loads `symptoms.pdf`, splits its text into overlapping chunks, stores embeddings in Chroma, retrieves the three closest chunks, and asks the model to answer using only the retrieved context.

### Multi-Agent Routing

`multiagent.py` uses a router agent with fruit and vegetable specialist tools. The specialist agents use domain-specific lookup functions and return concise answers.

### Structured Information Extraction

`prompt_template.py` sends text about Elon Musk to a Groq model configured to return a Pydantic `User` object containing name, age, companies, and net worth.

## Project Notes

- `get_weather()` in `agent.py` is currently a placeholder and does not call an external weather service.
- `rag.py` is intended to use `symptoms.pdf`; add or change the source file if needed.
- RAG uses deterministic document IDs based on chunk content, so unchanged chunks are not duplicated.
- API usage may incur provider costs and is subject to model/provider availability.
