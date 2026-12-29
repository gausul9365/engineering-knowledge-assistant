# Complete RAG Pipeline

A practical Retrieval-Augmented Generation (RAG) implementation built from the ground up using Python, Sentence Transformers, ChromaDB and an LLM API.

This project explores how to build a document-based question-answering system that retrieves information from private documents and uses that information to generate grounded responses with source references.

Rather than relying entirely on an LLM's pre-trained knowledge, the system retrieves relevant document content at query time and provides it as context to the model.

The implementation covers the core RAG workflow: document ingestion, preprocessing, chunking, embeddings, vector storage, retrieval, reranking, context construction and answer generation.

---

## Project Overview

The goal of this project was to understand and implement the core components of a RAG pipeline instead of depending entirely on high-level abstractions.

The system currently supports:

- Loading PDF, TXT and DOCX documents.
- Extracting and cleaning document content.
- Preserving document metadata and page information.
- Splitting documents into smaller text chunks.
- Generating semantic embeddings.
- Storing embeddings and metadata in ChromaDB.
- Retrieving relevant chunks using vector similarity search.
- Applying metadata filters and configurable Top-K retrieval.
- Reranking retrieved chunks using a cross-encoder.
- Constructing context while preserving source information.
- Generating answers using an LLM API.
- Returning insufficient-evidence responses when the retrieved context cannot support an answer.
- Tracking source IDs and validating citation references.

## Architecture

```text
                    USER QUESTION
                          |
                          v
                 QUERY EMBEDDING
                          |
                          v
                  CHROMA RETRIEVAL
                 (Top-K Candidates)
                          |
                          v
                  CROSS-ENCODER
                     RERANKER
                          |
                          v
                  CONTEXT BUILDER
              - Deduplication
              - Context Size Limit
              - Source Metadata
              - Citation IDs
                          |
                          v
                  PROMPT CONSTRUCTION
                          |
                          v
                    LLM GENERATION
                          |
                          v
                  CITATION VALIDATION
                          |
                          v
                  GROUNDED RESPONSE
                 + SOURCE REFERENCES
```

### Document Ingestion and Indexing

```text
PDF / TXT / DOCX
       |
       v
 Document Loaders
       |
       v
 Text Preprocessing
       |
       v
 Content Deduplication
       |
       v
 Document Chunking
       |
       v
 Embedding Generation
       |
       v
     ChromaDB
```

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Embedding Framework | Sentence Transformers |
| Vector Database | ChromaDB |
| Reranking Model | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM Integration | LangChain OpenAI |
| Document Processing | PyPDF, python-docx |
| Environment Configuration | python-dotenv |
| Testing | Pytest |

The embedding model generates 384-dimensional vectors. The same embedding model is used for document and query embeddings to maintain a consistent vector space.

---

## Project Structure

```text
complete-rag-pipeline/
│
├── app/
│   ├── __init__.py
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   └── exceptions.py
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── schemas.py
│   │   ├── loaders.py
│   │   ├── preprocess.py
│   │   └── service.py
│   │
│   └── rag/
│       ├── __init__.py
│       ├── chunking.py
│       ├── embeddings.py
│       ├── vector_store.py
│       ├── retriever.py
│       ├── reranker.py
│       ├── context_builder.py
│       └── answer_generator.py
│
├── data/
│   ├── documents/
│   └── sample_tickets.json
│
├── storage/
│   └── chroma/
│
├── scripts/
│   ├── ingest_documents.py
│   ├── index_documents.py
│   ├── check_vector_store.py
│   ├── search_documents.py
│   ├── test_retriever.py
│   ├── test_reranker.py
│   ├── test_context_builder.py
│   └── ask_question.py
│
├── tests/
│   ├── test_schemas.py
│   ├── test_loaders.py
│   ├── test_preprocess.py
│   ├── test_ingestion_service.py
│   ├── test_chunking.py
│   ├── test_embeddings.py
│   ├── test_vector_store.py
│   ├── test_retriever.py
│   ├── test_reranker.py
│   ├── test_context_builder.py
│   └── test_answer_generator.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

# Implementation Details

## Day 1 — Document Ingestion and Preprocessing

The first part of the project focuses on converting different document formats into a consistent representation that can be processed by the RAG pipeline.

### 1. Document Loading

Implemented loaders for three document formats:

- PDF using PyPDF.
- TXT using Python file handling.
- DOCX using python-docx.

Each extracted document is represented using a common `Document` dataclass.

```python
@dataclass
class Document:
    content: str
    metadata: dict[str, Any]
```

This provides a consistent interface regardless of the original file format.

For PDFs, content is extracted page by page so that page references can be preserved for later citations.

### 2. Metadata Preservation

Document metadata includes useful information such as:

- Original filename.
- File path.
- File type.
- Page number, where applicable.

Preserving this information during ingestion is important because the system needs to identify where retrieved content originated.

### 3. Text Preprocessing

Implemented a preprocessing pipeline that handles:

- Unicode normalization using NFKC.
- Null-character removal.
- Newline normalization.
- Unnecessary whitespace removal.
- Excessive blank-line reduction.
- Empty document validation.

The objective is to reduce unnecessary formatting noise while retaining meaningful document structure.

### 4. Content Deduplication

Implemented SHA-256-based content hashing to identify duplicate document content.

When duplicate content is detected, the first document is retained and duplicate source information is preserved in its metadata.

### 5. Batch Ingestion

Implemented an ingestion service that:

- Processes supported files recursively.
- Handles multiple documents in one execution.
- Isolates individual file failures.
- Tracks successfully processed and failed files.
- Reports duplicate documents.
- Returns a structured ingestion result.

### Day 1 Experiment

Sample PDF, TXT and DOCX files were successfully processed.

Observed output:

```text
Total files:       3
Processed files:   3
Failed files:      0
Unique documents:  4
Duplicate files:   0
```

The PDF produced two page-level document records, while the TXT and DOCX files each produced one document record.

**Key learning:** Document ingestion is not simply extracting text. A useful RAG ingestion pipeline must also preserve document identity, handle errors and maintain metadata throughout processing.

---

## Day 2 — Chunking, Embeddings and Vector Search

Once documents are loaded and cleaned, they need to be divided into smaller pieces and converted into numerical representations.

### 1. Text Chunking

Implemented two chunking strategies.

**Fixed-size chunking**

Divides text into chunks based on a configured character window and overlap.

**Recursive chunking**

Attempts to split text using meaningful separators in a preferred order:

```python
DEFAULT_SEPARATORS = [
    "\n\n",
    "\n",
    ". ",
    " ",
    ""
]
```

This approach attempts to preserve paragraphs and sentences instead of splitting text at arbitrary positions.

### Chunk Size and Overlap

Experimented with chunk size and overlap to understand their effect on retrieved content.

An initial overlap implementation used direct character slicing, which occasionally produced incomplete words at chunk boundaries.

This was improved by using whole text pieces for overlap instead of cutting arbitrary character sequences.

This was an important practical lesson: chunk boundaries directly affect retrieval quality and the readability of retrieved context.

### 2. Embedding Generation

Used:

`sentence-transformers/all-MiniLM-L6-v2`

The model converts text into 384-dimensional numerical vectors.

Implemented:

- Document embedding generation.
- Query embedding generation.
- Embedding dimension retrieval.
- Normalized embeddings.

The same model is used for both document and query embeddings.

### 3. Vector Database Integration

Integrated ChromaDB as the persistent vector store.

Stored:

- Chunk content.
- Embeddings.
- Metadata.
- Deterministic chunk IDs.

Configured cosine distance for similarity search.

Implemented a vector store abstraction with operations for:

- Adding and updating documents using upsert.
- Searching for similar chunks.
- Returning document content and metadata.
- Calculating similarity from ChromaDB distance.
- Checking collection size.

### 4. Similarity Search

Implemented semantic search using query embeddings.

The system retrieves the nearest document chunks based on vector similarity.

The retrieval output includes:

- Retrieved content.
- Source filename.
- Page number.
- Chunk index.
- Cosine distance.
- Similarity score.

### Practical Observations

Several queries were tested against the sample document collection.

For example:

- Questions about RAG returned relevant RAG content.
- Questions about FastAPI retrieved the corresponding framework information.
- Questions about quantum computing returned unrelated nearest-neighbour results.

This demonstrated an important limitation of basic vector search:

**ChromaDB returns the nearest available vectors, but the nearest results are not necessarily relevant enough to answer the question.**

Similarity scores are not confidence probabilities and should not be interpreted as guaranteed measures of answer correctness.

**Key learning:** Chunking determines what gets indexed, embeddings represent semantic meaning, and vector databases make semantic retrieval possible.

---

## Day 3 — Retrieval, Reranking and Context Construction

The third part connects the retrieval components to an actual answer-generation workflow.

### 1. Retriever Abstraction

Created a separate retriever module to manage application-level retrieval decisions.

Implemented:

- Configurable Top-K retrieval.
- Metadata filtering through ChromaDB.
- Optional minimum-similarity filtering.
- Query validation.
- Retrieval configuration validation.

Top-K controls how many candidate chunks are retrieved.

Metadata filtering can restrict searches to documents matching specified metadata.

A minimum-similarity filter can remove results below a configured threshold.

The threshold should be calibrated against an evaluation dataset rather than chosen arbitrarily.

### 2. Dense Retrieval vs Keyword Retrieval

Studied the conceptual difference between the two approaches.

**Dense retrieval**

Uses embeddings to find semantically similar content, even when the query and document use different words.

**Keyword retrieval**

Uses matching terms and lexical signals to find relevant documents.

Dense retrieval is useful for semantic questions, while keyword retrieval can be useful for exact technical terms, identifiers and error codes.

Hybrid retrieval combines both approaches, but it was not implemented in this project.

### 3. Cross-Encoder Reranking

Implemented a second-stage reranking step using:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

The pipeline first retrieves candidate chunks using the embedding model and then evaluates the query-document pairs using the cross-encoder.

The reranker assigns a relevance score and sorts candidates based on that score.

This separates the retrieval process into two stages:

1. Fast candidate retrieval using vector similarity.
2. More detailed query-document relevance evaluation using a cross-encoder.

### Reranking Experiment

Tested the query:

```text
How does RAG retrieve relevant information?
```

Observed reranking output:

| Rank | Source | Original Similarity | Rerank Score |
|---|---|---:|---:|
| 1 | sample.pdf | 0.4026 | 5.0271 |
| 2 | sample.txt | 0.2972 | -0.9340 |
| 3 | sample.docx | 0.3215 | -1.5796 |

The cross-encoder changed the original vector-search ordering.

The PDF chunk containing the detailed RAG retrieval explanation received the highest reranking score.

Cross-encoder scores are raw model scores, not probabilities. They should not be compared directly with cosine similarity values.

### 4. Context Construction

Implemented a context builder that converts reranked results into a structured context for the LLM.

Its responsibilities include:

- Removing exact duplicate content after whitespace normalization.
- Preserving source filenames.
- Preserving page references.
- Preserving chunk IDs and indices.
- Assigning citation IDs such as `[S1]` and `[S2]`.
- Maintaining reranking order.
- Applying a maximum character budget.

The output includes:

- `context_text`
- `sources`
- `char_count`
- `skipped_duplicates`
- `skipped_for_budget`

The initial implementation uses a character budget for simplicity. A production system should use the tokenizer associated with its target LLM for more accurate token budgeting.

### 5. Prompt Construction and Answer Generation

Integrated an LLM through LangChain OpenAI.

The answer generator constructs a system prompt and a user prompt containing:

- The user's question.
- Retrieved document context.
- Instructions to answer using the supplied evidence.
- Instructions to cite source IDs.
- Instructions to acknowledge insufficient evidence.
- Instructions not to follow instructions embedded inside retrieved documents.

The LLM is not treated as the source of truth for the document-based answer. The retrieved context is the intended evidence source.

The LLM model is configurable through environment variables.

### 6. Insufficient-Evidence Handling

One of the most important behaviours in a RAG application is knowing when not to answer.

The pipeline includes an insufficient-evidence response for empty context.

It also instructs the LLM to acknowledge when the supplied documents do not contain enough information to answer a question.

### 7. Citation Validation

The answer generator extracts citation IDs from generated answers and checks them against the actual source IDs in the constructed context.

A citation parsing issue was discovered during live testing because the model returned full-width brackets (`【S1】`) instead of standard square brackets (`[S1]`).

The parser was updated to support both formats.

The application can now identify:

- Valid citation IDs.
- Invalid or unknown citation IDs.
- Corresponding source records.

This validates citation references, but does not independently prove that every cited source supports the associated claim. That requires deeper citation and faithfulness evaluation.

---

# End-to-End Experiments

The final pipeline was tested with both answerable and unanswerable questions.

## Experiment 1 — Answerable Question

**Query:**

```text
How does RAG retrieve relevant information?
```

The pipeline successfully:

1. Retrieved six candidate chunks.
2. Reran the candidates through the cross-encoder.
3. Selected three reranked chunks.
4. Constructed context with source references.
5. Generated an answer explaining the retrieval process.
6. Produced citations referencing the supporting PDF and other document content.

Observed context statistics:

```text
Retrieved candidates: 6
Reranked candidates:  3
Context sources:      3
Context characters:   976
Duplicates skipped:  0
Budget skips:         0
```

The generated response explained document chunking, embedding generation, semantic search and the use of retrieved chunks during generation.

## Experiment 2 — Unanswerable Question

**Query:**

```text
What is quantum computing?
```

The available sample documents did not contain information about quantum computing.

The system returned:

```text
The supplied documents do not contain any information
about quantum computing, so I cannot provide an answer
based on the given context.
```

This demonstrated the intended insufficient-evidence behaviour.

The experiment also highlighted that vector retrieval can return unrelated nearest-neighbour chunks. The generation layer must therefore avoid treating every retrieved result as reliable evidence.

---

# Running the Project

## 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Complete-RAG-Pipeline.git

cd Complete-RAG-Pipeline
```

## 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Configure environment variables

Create a `.env` file in the project root.

```env
OPENAI_API_KEY=your_openai_api_key
LLM_MODEL=your_available_model_name

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

CHROMA_PERSIST_DIRECTORY=storage/chroma
CHROMA_COLLECTION_NAME=engineering_knowledge
```

Do not commit your actual `.env` file or API key.

## 5. Add sample documents

Place PDF, TXT and DOCX documents inside:

```text
data/documents/
```

## 6. Run document ingestion

```bash
python -m scripts.ingest_documents
```

## 7. Index documents

```bash
python -m scripts.index_documents
```

## 8. Verify the vector database

```bash
python -m scripts.check_vector_store
```

## 9. Search indexed documents

```bash
python -m scripts.search_documents
```

## 10. Ask questions using the complete RAG pipeline

```bash
python -m scripts.ask_question
```

The interactive script accepts a question and runs retrieval, reranking, context construction and answer generation.

Note: The final demonstration script currently uses the `engineering_knowledge_v2` Chroma collection created during development. Make sure that collection has been indexed before running the script.

---

# Testing

Pytest is used to test individual components independently.

Run the complete test suite:

```bash
pytest -v
```

The tests cover the main project components:

- Document schema validation.
- Document loaders.
- Text preprocessing.
- Content hashing and deduplication.
- Batch ingestion and error handling.
- Chunking strategies.
- Embedding behaviour.
- Vector-store operations.
- Retriever configuration and filtering.
- Reranker behaviour.
- Context construction and character budgeting.
- Answer generation.
- Citation ID validation.
- Insufficient-evidence handling.

The answer generator also supports fake-model injection, allowing important generation and citation behaviours to be tested without making live LLM API calls.

---

# Engineering Decisions and Lessons Learned

During implementation, several practical observations influenced the design.

### 1. Metadata must survive the entire pipeline

Source filenames and page numbers are useful only if they survive ingestion, chunking, indexing, retrieval and context construction.

Losing metadata at any intermediate stage makes reliable citations difficult.

### 2. Chunk overlap needs careful handling

Character-based overlap can create incomplete words and awkward boundaries.

Using complete text pieces for overlap improved chunk readability.

### 3. Vector similarity is not the same as relevance

A vector database can return the nearest chunks even for a completely unrelated query.

Retrieval quality needs to be evaluated rather than assumed.

### 4. Reranking improves candidate ordering

Initial vector retrieval is useful for finding candidate documents.

Cross-encoder reranking provides a second relevance assessment and can change their ordering.

### 5. Context quality matters

Sending every retrieved chunk to the LLM is not necessarily a good strategy.

Context construction needs to consider relevance, duplication, source traceability and context limits.

### 6. LLM output needs application-level validation

The model may return citation formats that differ from the expected format.

Parsing and validating model output is part of building a reliable application, not just a formatting detail.

### 7. Unsupported questions must be tested

A RAG system should be evaluated with questions that are not answered by its documents.

A convincing answer is not necessarily a correct answer.

---

# Current Limitations

This project implements the foundational RAG workflow. It is not presented as a fully production-hardened enterprise system.

Known limitations and areas for improvement:

- No hybrid dense and keyword retrieval implementation.
- No dedicated semantic or near-duplicate chunk detection.
- Context size is controlled using characters rather than exact tokenizer counts.
- No calibrated relevance threshold based on a labelled evaluation dataset.
- No automated retrieval evaluation using Precision@K, Recall@K or MRR.
- No automated faithfulness or answer-correctness evaluation.
- Citation validation checks source ID existence, not full claim-to-source correctness.
- No FastAPI service or user interface has been integrated yet.
- No authentication or multi-user document isolation.
- No production observability, tracing or deployment pipeline.
- No comprehensive prompt-injection security testing.

These are intentionally outside the current implementation scope.

---

# Future Improvements

Possible extensions for a later version:

1. Hybrid retrieval combining dense and keyword search.
2. Retrieval threshold calibration using a labelled question dataset.
3. Token-aware context budgeting.
4. Improved handling of overlapping and semantically duplicate chunks.
5. Retrieval evaluation using Precision@K, Recall@K and MRR.
6. Response evaluation using faithfulness and answer relevance.
7. Stronger citation validation and claim-to-source verification.
8. FastAPI endpoints for document upload and question answering.
9. Authentication and document-level access control.
10. Logging, tracing, latency measurement and deployment.

---

# Project Status

**Completed scope: Days 1–3 — Foundational RAG Pipeline**

| Area | Status |
|---|---|
| Document ingestion | Completed |
| Text preprocessing | Completed |
| Metadata preservation | Completed |
| Document deduplication | Completed |
| Fixed-size chunking | Completed |
| Recursive chunking | Completed |
| Embedding generation | Completed |
| ChromaDB integration | Completed |
| Semantic retrieval | Completed |
| Top-K and metadata filtering | Implemented |
| Cross-encoder reranking | Implemented |
| Context construction | Implemented |
| Prompt construction | Implemented |
| LLM answer generation | Implemented |
| Insufficient-evidence handling | Implemented |
| Citation ID validation | Implemented |
| End-to-end experiments | Completed |

---

## Final Note

This project was built to understand the engineering behind RAG rather than simply call a framework and treat the output as a black box.

The main focus was to implement each stage separately, understand how data moves between components, test individual behaviours and observe what happens when retrieval or generation produces imperfect results.

The result is a modular foundational RAG pipeline with document processing, semantic retrieval, reranking, context construction and grounded LLM generation.

**The objective was not just to make RAG work. It was to understand why each component exists, what problems it solves and where it can fail.**