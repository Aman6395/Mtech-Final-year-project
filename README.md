# Mtech Final Year Project: RAG with Guardrails

A Retrieval-Augmented Generation (RAG) project. It parses PDFs with Docling, chunks them,
and applies NVIDIA NeMo Guardrails (input/output checks) around the question-answering flow.

## 1. Prerequisites

| Requirement | Version / notes |
|---|---|
| Python | **3.12** (see `.python-version`; `requires-python >= 3.12`) |
| Git | to clone the repo |
| uv (recommended) | Python package manager. Install: https://docs.astral.sh/uv/getting-started/installation/ |
| Internet access | needed on first run to download Hugging Face models (e.g. `sentence-transformers/all-MiniLM-L6-v2`) and Docling models |
| Gemini API key | needed for the guardrails LLM (https://aistudio.google.com/apikey) |
| Ollama (optional) | only if you use local models such as `qwen3-embedding:0.6b` |

Note: the project pins `torch==2.2.2` and `numpy<2`, so use Python 3.12 exactly.

## 2. Clone the repository

```powershell
git clone <your-repo-url>
cd Mtech-Final-year-project
```

## 3. Install dependencies

### Option A: uv (recommended, uses the locked versions in `uv.lock`)

```powershell
uv sync
```

`uv sync` creates `.venv` with Python 3.12 (uv downloads it automatically if missing) and installs
everything from `uv.lock`, including the dev dependencies (pytest).

### Option B: pip with `requirements.txt`

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS / Linux: `python3.12 -m venv .venv` then `source .venv/bin/activate`.

`requirements.txt` is exported from `uv.lock`. Regenerate it after dependency changes with:

```powershell
uv export --no-hashes --format requirements-txt -o requirements.txt
```

## 4. Configure environment variables

```powershell
copy .env.example .env
```

Edit `.env` and put in your real Gemini API key. `.env` is git-ignored, so it is never pushed.

If guardrails cannot find a key, set it in the shell for the session:

```powershell
$env:OPENAI_API_KEY = "your-gemini-api-key"
```

## 5. Verify the setup

```powershell
uv run pytest
```

or, with the pip setup:

```powershell
pytest
```

Run the sample notebook with the `.venv` kernel: open `sample.ipynb` in VS Code or Jupyter and select
the `.venv` interpreter. `ipykernel` is already a dependency.

## 6. Project layout

```
data/raw/                  input PDFs (sample.pdf)
data/processed/            parsed Markdown and chunks.json output
src/rag_project/service/   document loading, chunking and chunk validation
src/rag_project/guardrails/ NeMo Guardrails service and config (config/config.yml)
tests/                     pytest tests
```

## Troubleshooting

- **`Python 3.12 not found`**: run `uv python install 3.12`, then `uv sync` again.
- **Torch / numpy import errors**: delete `.venv` and run `uv sync` again so the locked versions are used.
- **Hugging Face download fails**: check your internet connection or proxy. The first run downloads models into the local cache.
- **Guardrails authentication error**: check that `GEMINI_API_KEY` and `OPENAI_API_KEY` are set.


# project details

# PROJECT HANDOFF — M.Tech FINAL YEAR RAG PROJECT

**Project Title:** RAG System Implementation for Document Processing  
**Student:** Aman Babbar  
**University:** BITS Pilani — Work Integrated Learning Programme (WILP)  
**Programme:** M.Tech Artificial Intelligence and Machine Learning  
**Course:** AIMLCZG628T — Project Work  
**Organization / Project Location:** Deloitte Consulting India Pvt. Ltd., Bengaluru  
**Project Domain:** Generative AI, Large Language Models, Retrieval-Augmented Generation

---

# 1. PROJECT OBJECTIVE

The objective is to design and implement a document-processing Retrieval-Augmented Generation (RAG) system that allows users to ask natural-language questions about PDF documents and receive accurate, context-grounded answers.

The system should:

1. Accept PDF documents.
2. Extract document content, structure, and metadata.
3. Divide documents into meaningful chunks.
4. Generate vector embeddings.
5. Store document chunks and embeddings in a vector-enabled database.
6. Retrieve relevant information using semantic and keyword search.
7. Combine retrieval results using a hybrid retrieval strategy.
8. Rerank retrieved chunks based on query relevance.
9. Construct context from the most relevant chunks.
10. Pass the context and user question to an LLM.
11. Generate answers grounded in the source documents.
12. Return source references, including document names and page numbers.
13. Evaluate retrieval quality and answer quality.
14. Expose the functionality through an API.

The system should be modular, maintainable, testable, and designed with production deployment considerations.

## Important project direction

The project originally started with an educational use case involving teachers and students generating and solving questions from study material.

It was subsequently refined into a more general-purpose PDF document-processing RAG system.

The current implementation focuses on PDF document ingestion, retrieval, question answering, and source attribution.

---

# 2. USER'S DEVELOPMENT AND LEARNING PREFERENCES

The next LLM must follow these instructions when assisting with this project.

- Act as a technical instructor, mentor, and project reviewer.
- Proceed incrementally, one implementation step at a time.
- Explain why a component is required and the engineering reasoning behind it.
- Prefer asking the user to implement code and then reviewing it.
- Do not provide complete code unless explicitly requested.
- When complete code is requested, provide production-conscious, readable code.
- Avoid unnecessary explanations, tangents, and unrelated suggestions.
- Do not move to the next implementation stage until the current stage has been tested and confirmed.
- When debugging, inspect actual error messages and outputs before recommending changes.
- Explain architectural decisions, trade-offs, and interview/viva implications.
- Keep existing working implementations intact unless there is a clear reason to modify them.

The user is building this project for both academic submission and technical interviews. Explain concepts at an engineering and production-system level.

---

# 3. TECHNOLOGY STACK

## Programming and development

| Component | Technology |
|---|---|
| Programming language | Python |
| Python version | 3.12 |
| Dependency management | uv |
| IDE | VS Code |
| Development environment | Virtual environment (.venv) |
| Configuration | python-dotenv |
| HTTP client | httpx |
| ORM | SQLAlchemy |
| Database driver | Psycopg 3 |

## Document processing

| Component | Technology |
|---|---|
| PDF loading and conversion | Docling |
| Document representation | Markdown |
| Chunking | Docling HybridChunker |
| Chunk metadata | Page numbers, headings, chunk indices |

## Embeddings and retrieval

| Component | Technology |
|---|---|
| Embedding model | Qwen/Qwen3-Embedding-0.6B |
| Embedding framework | Sentence Transformers |
| Embedding dimension | 1024 |
| Vector database | PostgreSQL + pgvector |
| Vector retrieval | Cosine similarity |
| Vector index | HNSW |
| Keyword retrieval | PostgreSQL Full-Text Search |
| Keyword index | GIN |
| Hybrid retrieval | Reciprocal Rank Fusion (RRF) |
| Reranking model | BAAI/bge-reranker-base |

## LLM

| Component | Technology |
|---|---|
| Model | Qwen3-4B |
| Model runtime | Ollama |
| Inference | Local machine |
| API interface | Ollama native chat API |
| HTTP client | httpx |
| Generation | Asynchronous |

## Important distinction

The embedding model and the generation model are separate:

- Embeddings: `Qwen/Qwen3-Embedding-0.6B`
- LLM generation: `qwen3:4b` through Ollama

Do not confuse these two models.

---

# 4. PROJECT DIRECTORY STRUCTURE

The project folder is:

`Mtech-Final-year-project`

Python package is located under:

`src/rag_project/`

The project uses a `src`-based Python package structure.

The current relevant service structure is:

```text
Mtech-Final-year-project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── storage/
│
├── tests/
│
├── src/
│   └── rag_project/
│       ├── service/
│       │   ├── document_service.py
│       │   ├── chunking_service.py
│       │   ├── embedding_service.py
│       │   ├── database_service.py
│       │   ├── retrieval_service.py
│       │   ├── reranker_service.py
│       │   ├── context_service.py
│       │   ├── llm_service.py
│       │   └── rag_service.py
│       │
│       ├── models/
│       │   └── document_chunk.py
│       │
│       └── ...
│
├── .venv/
├── pyproject.toml
└── uv.lock
```

The exact filenames for every module should be verified against the current repository before making structural changes.

---

# 5. IMPLEMENTATION COMPLETED

The following components have already been implemented and tested.

## 5.1 Document ingestion — Docling

Docling is used to load and process PDF documents.

The document is converted into a structured representation and subsequently exported as Markdown.

This preserves useful document structure such as headings, tables, and layout-related information.

## 5.2 Document chunking — HybridChunker

Docling's `HybridChunker` is used for document chunking.

The chunking process preserves structural information and generates metadata.

Previously measured processing benchmark:

| Operation | Approximate time |
|---|---:|
| PDF conversion | 508.52 seconds |
| Markdown export | 1.33 seconds |
| Hybrid chunking | 3.75 seconds |
| Total | 513.60 seconds |

One benchmark produced:

- Total chunks: 43
- Maximum tokens: 500
- Average tokens: 335.37

Page number extraction was initially an issue, but it was subsequently resolved.

Current chunk metadata includes:

- `chunk_index`
- `text`
- `raw_text`
- `headings`
- `page_numbers`
- `page_start`
- `page_end`

## 5.3 Embedding generation

Embedding model:

`Qwen/Qwen3-Embedding-0.6B`

Embedding dimension:

`1024`

The implementation uses Sentence Transformers with:

- `encode_query()` for user queries.
- `encode_document()` for document chunks.

Query and document embeddings are used for semantic similarity retrieval.

## 5.4 PostgreSQL + pgvector

A local PostgreSQL Docker container was configured.

Container name:

`rag-postgres`

Image:

`pgvector/pgvector:pg17`

Installed pgvector extension:

`0.8.7`

The database uses SQLAlchemy and Psycopg 3.

A `document_chunks` table was created with vector embeddings and keyword-search support.

The implementation was tested and insertion of document chunks was verified.

### Database indexes

The following indexes were verified:

```sql
document_chunks_pkey
```

Primary-key B-tree index.

```sql
ix_document_chunks_embedding
```

HNSW vector index using cosine distance:

`vector_cosine_ops`

```sql
ix_document_chunks_search_vector
```

GIN index for PostgreSQL full-text search.

```sql
ix_document_chunks_document_id
```

B-tree index for document ID.

### Database capabilities

The database supports:

- Vector storage.
- Semantic similarity retrieval.
- PostgreSQL full-text search.
- Hybrid retrieval.
- Filtering by document ID.
- Efficient vector indexing.

## 5.5 Semantic retrieval

Implemented in `RetrievalService`.

The service uses the embedding model to convert a user query into a vector and searches PostgreSQL using cosine similarity.

## 5.6 Keyword retrieval

PostgreSQL Full-Text Search is implemented.

The implementation uses:

- `plainto_tsquery`
- `ts_rank`
- `@@` matching operator

This allows keyword-based retrieval alongside semantic search.

## 5.7 Hybrid retrieval — Reciprocal Rank Fusion

Semantic and keyword search results are combined using Reciprocal Rank Fusion (RRF).

The purpose is to benefit from both retrieval approaches:

- Semantic retrieval finds conceptually related content.
- Keyword retrieval finds exact terms and phrases.

RRF combines the rankings into a unified result list.

## 5.8 Cross-encoder reranking

Reranking model:

`BAAI/bge-reranker-base`

The reranker evaluates the relevance of each retrieved document chunk against the original user query.

It is integrated into `RetrievalService.hybrid_search()`.

The relevant implementation flow is:

```python
reranked_results = self.reranker_service.rerank_documents(
    query=query,
    document_chunk=ranked_results
)

return reranked_results[:top_k]
```

The implementation was tested successfully.

## 5.9 Context assembly

Implemented in:

`src/rag_project/service/context_service.py`

The service:

1. Accepts reranked document chunks.
2. Selects the required number of chunks.
3. Constructs a combined context.
4. Assigns source numbers.
5. Preserves source metadata.

Example output:

```python
{
    "context": context,
    "sources": sources
}
```

The source metadata contains:

```python
{
    "chunk_id": "...",
    "document_id": "...",
    "chunk_index": 1,
    "page_numbers": [1],
    "rerank_score": 0.04569
}
```

The context is formatted using labels such as:

```text
[Source 1]
Page Numbers: [1]
Content:
...

[Source 2]
Page Numbers: [1]
Content:
...
```

## 5.10 Local LLM integration

The selected model is:

`qwen3:4b`

It is running locally through Ollama.

Ollama server:

`http://localhost:11434`

The model was pulled successfully and tested.

### Important debugging history

Initially, the OpenAI-compatible endpoint:

`/v1/chat/completions`

returned an empty `message.content`, while reasoning information appeared separately.

Disabling thinking through that endpoint did not solve the issue.

Testing Ollama's native API:

`/api/chat`

with:

```python
"think": False
```

successfully returned generated content.

Therefore, the implementation was changed to use Ollama's native API.

### Current LLMService implementation

File:

`src/rag_project/service/llm_service.py`

Current implementation:

```python
import logging
import httpx

logger = logging.getLogger(__name__)


class LLMService:

    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key: str | None = None
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

        if not self.model_name.strip():
            raise ValueError("Model name cannot be empty.")

        if not self.base_url.strip():
            raise ValueError("Base URL cannot be empty.")

        logger.info(
            "LLMService initialized with model: %s",
            self.model_name
        )

    async def generate(
        self,
        prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1024
    ) -> str:

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not 0 <= temperature <= 2:
            raise ValueError("Temperature must be between 0 and 2.")

        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero.")

        headers = {
            "Content-Type": "application/json"
        }

        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "think": False,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:

                response = await client.post(
                    f"{self.base_url}/api/chat",
                    headers=headers,
                    json=payload
                )

                response.raise_for_status()

                result = response.json()

                content = result["message"]["content"]

                if not content or not content.strip():
                    raise ValueError(
                        "LLM returned an empty response."
                    )

                return content.strip()

        except httpx.HTTPStatusError:
            logger.exception(
                "LLM API returned an HTTP error."
            )
            raise

        except httpx.RequestError:
            logger.exception(
                "Failed to connect to the LLM server."
            )
            raise

        except (KeyError, IndexError, TypeError):
            logger.exception(
                "Unexpected LLM API response format."
            )
            raise
```

This implementation is working and successfully generates responses.

Note: The current implementation is Ollama-specific. A provider abstraction for Ollama and vLLM may be introduced later.

## 5.11 RAG orchestration service

Implemented in:

`src/rag_project/service/rag_service.py`

The purpose is to coordinate the complete RAG workflow.

It receives three dependencies:

- `RetrievalService`
- `ContextService`
- `LLMService`

### Current implementation

```python
import logging

from rag_project.service.retrieval_service import RetrievalService
from rag_project.service.context_service import ContextService
from rag_project.service.llm_service import LLMService

logger = logging.getLogger(__name__)


class RAGService:

    def __init__(
        self,
        retrieval_service: RetrievalService,
        context_service: ContextService,
        llm_service: LLMService
    ):
        self.retrieval_service = retrieval_service
        self.context_service = context_service
        self.llm_service = llm_service

        logger.info("RAGService initialized successfully.")

    async def ask(
        self,
        query: str,
        top_k: int = 5,
        temperature: float = 0.2,
        max_tokens: int = 1024
    ) -> dict:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        logger.info("Processing RAG query: %s", query)

        # Step 1: Retrieve and rerank relevant document chunks
        retrieved_chunks = self.retrieval_service.hybrid_search(
            query=query,
            top_k=top_k
        )

        if not retrieved_chunks:
            logger.warning("No relevant documents found.")

            return {
                "answer": "I could not find relevant information in the provided documents.",
                "sources": []
            }

        # Step 2: Assemble context and source metadata
        context_result = self.context_service.build_context(
            document_chunks=retrieved_chunks,
            max_chunks=top_k
        )

        context = context_result["context"]
        sources = context_result["sources"]

        if not context or not context.strip():
            logger.warning("Context assembly returned empty context.")

            return {
                "answer": "I could not find relevant information in the provided documents.",
                "sources": []
            }

        # Step 3: Build the RAG prompt
        prompt = f"""
You are a helpful AI assistant. Answer the user's question using
only the information provided in the context below.

Instructions:
1. Use only the supplied context to answer.
2. Do not invent facts or information.
3. If the answer is not available in the context, clearly say so.
4. Keep the answer clear and relevant.
5. Refer to the source numbers when appropriate.

Context:
{context}

User Question:
{query}

Answer:
"""

        # Step 4: Generate answer using the LLM
        answer = await self.llm_service.generate(
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens
        )

        logger.info("RAG query processed successfully.")

        # Step 5: Return answer and source metadata
        return {
            "answer": answer,
            "sources": sources
        }
```

This implementation has been tested successfully.

Important: The current retrieval method is synchronous, while LLM generation is asynchronous.

---

# 6. CURRENT NOTEBOOK INITIALIZATION

The following notebook code successfully initializes the services and executes the RAG pipeline.

```python
from rag_project.service.rag_service import RAGService
from rag_project.service.retrieval_service import RetrievalService
from rag_project.service.context_service import ContextService
from rag_project.service.llm_service import LLMService
from rag_project.service.embedding_service import EmbeddingService
from rag_project.service.reranker_service import RerankerService

from dotenv import load_dotenv
load_dotenv(override=True)

from rag_project.service.database_service import DatabaseService

db = DatabaseService()
db.connect()

llm_service = LLMService(
    model_name="qwen3:4b",
    base_url="http://localhost:11434"
)

context_service = ContextService()
embedding_service = EmbeddingService()
reranker_service = RerankerService()

retrieval = RetrievalService(
    database_service=db,
    embedding_service=embedding_service,
    reranker_service=reranker_service
)

rag_service = RAGService(
    retrieval_service=retrieval,
    context_service=context_service,
    llm_service=llm_service
)
```

### End-to-end RAG query

```python
response = await rag_service.ask(
    query="What is the main topic of the document?",
    top_k=5
)

print(response["answer"])
print(response["sources"])
```

This is working.

### Notebook variable names

The current notebook uses:

- `db`
- `llm_service`
- `context_service`
- `embedding_service`
- `reranker_service`
- `retrieval`
- `rag_service`
- `response`

Do not assume notebook variables always exist after a kernel restart. Reinitialize services if necessary.

---

# 7. LATEST PROJECT STATUS

The following components are completed:

| Component | Status |
|---|---|
| PDF document ingestion | Completed |
| Docling document conversion | Completed |
| Markdown export | Completed |
| HybridChunker chunking | Completed |
| Page number extraction | Completed |
| Embedding generation | Completed |
| PostgreSQL setup | Completed |
| pgvector integration | Completed |
| SQLAlchemy database service | Completed |
| Document chunk storage | Completed |
| HNSW vector indexing | Completed |
| PostgreSQL full-text search | Completed |
| GIN indexing | Completed |
| Semantic retrieval | Completed |
| Keyword retrieval | Completed |
| Hybrid retrieval | Completed |
| Reciprocal Rank Fusion | Completed |
| Cross-encoder reranking | Completed |
| Context assembly | Completed |
| Local Ollama LLM integration | Completed |
| RAG orchestration | Completed |
| End-to-end question answering | Completed |

The system currently supports:

**PDF → Docling → Chunking → Embeddings → PostgreSQL → Semantic + Keyword Search → RRF → Reranking → Context Assembly → Qwen3-4B → Answer + Sources**

---

# 8. CURRENT TASK — SOURCE ATTRIBUTION

This is where the project work currently stands.

The next implementation phase is source attribution and citation validation.

The objective is to make the LLM generate answers with references to the retrieved source chunks.

Example desired answer:

"The document introduces DocLayNet, a human-annotated dataset designed for document-layout analysis [Source 1]."

The response should contain source metadata such as:

```python
{
    "source_id": 1,
    "document_id": "...",
    "document_name": "DocLayNet.pdf",
    "chunk_id": "...",
    "page_numbers": [1],
    "rerank_score": 0.04569
}
```

## 8.1 Latest context inspection

The user executed:

```python
query = "What is the main topic of the document?"

retrieved_chunks = retrieval.hybrid_search(
    query=query,
    top_k=5
)

context_result = context_service.build_context(
    document_chunks=retrieved_chunks,
    max_chunks=5
)

print(context_result["context"])

for source in context_result["sources"]:
    print(source)
```

### Actual output

```text
========== CONTEXT ==========

[Source 1]
Page Numbers: [1]
Content:
KEYWORDS
PDF document conversion, layout segmentation, object-detection, data set, Machine Learning

[Source 2]
Page Numbers: [1]
Content:
DocLayNet: A Large Human-Annotated Dataset for Document-Layout Analysis
Birgit Pfitzmann IBM Research Rueschlikon, Switzerland bpf@zurich.ibm.com Christoph Auer IBM Research Rueschlikon, Switzerland cau@zurich.ibm.com Michele Dolfi IBM Research Rueschlikon, Switzerland dol@zurich.ibm.com
Ahmed S. Nassar IBM Research
Rueschlikon, Switzerland ahn@zurich.ibm.com Peter Staar IBM Research Rueschlikon, Switzerland taa@zurich.ibm.com
Figure 1: Four examples of complex page layouts across different document categories
```

Sources:

```python
[
    {
        'chunk_id': '8a4bf984-e537-44ff-8689-f60987dd58ad',
        'document_id': '0b35f202-5b11-444d-bc32-58ccf5f6937f',
        'chunk_index': 1,
        'page_numbers': [1],
        'rerank_score': 0.04569694399833679
    },
    {
        'chunk_id': 'da4e22dd-cce9-4dba-9f2f-e82f8ca3c098',
        'document_id': '0b35f202-5b11-444d-bc32-58ccf5f6937f',
        'chunk_index': 0,
        'page_numbers': [1],
        'rerank_score': 0.0010433339048177004
    }
]
```

## 8.2 Identified missing information

The current source metadata contains:

- `chunk_id`
- `document_id`
- `chunk_index`
- `page_numbers`
- `rerank_score`

However, it does not contain:

- `document_name`
- Original PDF filename
- Potentially document-level metadata

The document UUID is available:

`0b35f202-5b11-444d-bc32-58ccf5f6937f`

The next step already proposed is to inspect PostgreSQL tables and determine where document-level information is stored.

The user has not yet run the inspection commands.

Suggested commands:

```python
from sqlalchemy import inspect

inspector = inspect(db.engine)

print("Database tables:")

for table in inspector.get_table_names():
    print(table)
```

Then:

```python
if "documents" in inspector.get_table_names():
    for column in inspector.get_columns("documents"):
        print(column["name"], column["type"])
```

Important: Do not assume a separate `documents` table exists. Inspect the actual database schema first.

After inspection, determine how to map the `document_id` to the original PDF filename.

Then implement source attribution without unnecessarily modifying working retrieval and context components.

## 8.3 Source attribution implementation plan

Recommended sequence:

1. Inspect database tables and models.
2. Identify how the original PDF filename is stored.
3. Map document UUIDs to filenames.
4. Add stable source identifiers to source metadata.
5. Update the RAG prompt to request citations in `[Source N]` format.
6. Validate citations against actual retrieved source identifiers.
7. Return answer, validated citations, and complete source metadata.
8. Test answers that have no supporting context.
9. Test answers that cite multiple chunks.
10. Ensure the model cannot introduce arbitrary source identifiers.

Do not blindly trust LLM-generated citations. Citation validation must be deterministic in application code.

---

# 9. REMAINING IMPLEMENTATION ROADMAP

After source attribution, continue with the following components.

## Phase 1 — Source attribution and citation validation

Current phase.

## Phase 2 — RAG evaluation

Build a proper evaluation strategy.

Potential retrieval metrics:

- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)

Potential answer-quality metrics:

- Faithfulness
- Answer relevancy
- Context relevancy
- Answer correctness, where reference answers are available

Also measure:

- Retrieval latency
- Reranking latency
- LLM inference latency
- End-to-end response latency

The evaluation strategy should be reproducible and suitable for an academic project report.

## Phase 3 — API development

Integrate the RAG system with a REST API, preferably FastAPI.

Expected capabilities:

- Upload PDF documents.
- Process documents.
- Ask questions.
- Return answers.
- Return source references.
- Handle invalid requests and failures.
- Expose health/status endpoints.

## Phase 4 — Testing

Add unit and integration tests for:

- Document processing
- Chunking
- Embedding generation
- Database insertion
- Retrieval
- Reranking
- Context assembly
- LLM generation
- RAG orchestration
- Source attribution
- API endpoints

## Phase 5 — Production hardening

Consider:

- Structured logging
- Configuration management
- Exception handling
- Async request handling
- Database connection lifecycle
- Input validation
- Resource management
- Document processing failures
- Model-serving limitations
- Performance optimization

## Phase 6 — Caching

The user explicitly wants the following in the future scope:

1. Caching
2. Semantic caching

These are NOT implemented yet.

Potential future work includes exact-query caching and semantic similarity-based cache lookup.

Do not mark these as completed.

## Phase 7 — Deployment

The final deployment environment has not yet been determined.

The current local setup uses Ollama and Qwen3-4B.

The user prefers a no-per-token-cost, self-hosted open-weight LLM approach.

The user has not confirmed the final deployment GPU availability or infrastructure.

Potential future model-serving architecture can be evaluated based on available compute, but do not assume GPU infrastructure exists.

---

# 10. IMPORTANT ARCHITECTURAL DECISIONS

The next LLM should preserve these decisions unless there is a strong technical reason to revisit them.

### A. PostgreSQL + pgvector instead of FAISS

The original project proposal mentioned FAISS, but the actual implementation has evolved to PostgreSQL + pgvector.

The current database supports both vector search and keyword search.

The implementation and final report should consistently describe the actual architecture rather than claiming FAISS is being used.

### B. Hybrid retrieval

The project intentionally combines semantic and keyword search.

Do not simplify the architecture to vector-only retrieval.

### C. RRF and reranking

These are two distinct stages:

- RRF combines rankings from different retrieval methods.
- Cross-encoder reranking scores candidate chunks against the query.

Both are already implemented.

### D. Context assembly is separate from retrieval

Keep `ContextService` responsible for context construction and source metadata.

Keep `RetrievalService` responsible for retrieving and reranking chunks.

### E. LLM service is separate from RAG orchestration

`LLMService` should only handle model inference.

`RAGService` should coordinate the complete RAG pipeline.

### F. Local model inference

Current LLM:

`qwen3:4b`

Runtime:

Ollama.

Current working endpoint:

`http://localhost:11434/api/chat`

Do not revert to the OpenAI-compatible endpoint without a specific reason, because it previously returned empty content in this setup.

---

# 11. KNOWN TECHNICAL CONSIDERATIONS

1. Python 3.12 is the current project environment.
2. Python dependencies are managed through uv.
3. Ollama is running locally on port 11434.
4. The Ollama service may already be running in the background. Starting another `ollama serve` can return an address-already-in-use error; this does not necessarily mean Ollama is unavailable.
5. Verify service status using:

```bash
curl http://localhost:11434/api/tags
```

6. Notebook variables can disappear after a kernel restart.
7. Reinitialize services when the kernel is restarted.
8. The current `RAGService.ask()` assumes synchronous retrieval and context assembly and asynchronous LLM generation.
9. The actual database schema must be inspected before changing document metadata.
10. The project is currently functional end-to-end, but source attribution and evaluation remain incomplete.

---

# 12. ACADEMIC AND INTERVIEW OBJECTIVES

The implementation should be understandable at the following levels:

**Implementation level:** Understand the code and service interactions.

**Conceptual level:** Explain why each technology and algorithm was selected.

**Architectural level:** Explain how data moves through the RAG system.

**Production level:** Explain scalability, reliability, latency, observability, and deployment trade-offs.

**Academic level:** Explain project methodology, evaluation metrics, experiments, limitations, and future scope.

The project report and presentation should distinguish clearly between:

- Implemented functionality
- Tested functionality
- Planned functionality
- Future scope

Do not claim that RAG completely eliminates hallucinations. Explain that grounding and source attribution can improve traceability and reduce unsupported answers, but do not guarantee correctness.

---

# 13. INSTRUCTIONS TO THE NEXT LLM — WHERE TO RESUME

You are taking over an existing M.Tech final-year RAG project.

The user has already implemented and tested:

- Docling document ingestion
- HybridChunker chunking
- Page metadata extraction
- Qwen3-Embedding-0.6B embeddings
- PostgreSQL + pgvector
- SQLAlchemy database integration
- HNSW vector indexing
- PostgreSQL full-text search
- Semantic retrieval
- Keyword retrieval
- Hybrid retrieval using RRF
- Cross-encoder reranking using BGE
- Context assembly
- Local Qwen3-4B inference using Ollama
- Async LLMService
- RAG orchestration through RAGService
- End-to-end question answering

The complete pipeline is working.

**Current task: Source attribution and citation validation.**

The user has shared the context output and source metadata.

The metadata includes `chunk_id`, `document_id`, `chunk_index`, `page_numbers`, and `rerank_score`, but does not include the original PDF filename.

The last instruction given was to inspect the database tables and determine where document-level metadata is stored.

The user has NOT yet shared the database inspection output.

### Start from here:

Ask the user to execute the following:

```python
from sqlalchemy import inspect

inspector = inspect(db.engine)

print("Database tables:")

for table in inspector.get_table_names():
    print(table)

if "documents" in inspector.get_table_names():
    for column in inspector.get_columns("documents"):
        print(column["name"], column["type"])
```

Inspect the output before recommending any code changes.

Do not restart the project from scratch.

Do not ask the user to repeat implementation details already documented here.

Do not provide unrelated AWS, career, or other project guidance.

Proceed one step at a time, maintaining the user's existing architecture and implementation.

**Your first response should acknowledge that you understand the project and continue with the database metadata inspection for source attribution.**