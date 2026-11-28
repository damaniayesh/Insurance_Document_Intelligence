
# Insurance Document Intelligence

## Description

Insurance Document Intelligence is a Retrieval-Augmented Generation (RAG) system designed to simplify the interpretation of complex insurance policy documents through evidence-backed answers.

The system combines structure-aware document processing, hybrid retrieval, section-aware candidate recovery, cross-encoder reranking, and adaptive context selection to retrieve relevant insurance provisions and generate answers with traceable citations.

Users can explore a built-in FEMA flood insurance policy library or upload their own PDF documents through a conversational interface.

## Objective

- Simplify the interpretation of complex insurance policies.
- Preserve document structure and policy-specific information during text extraction and chunking.
- Improve retrieval relevance through semantic and keyword-based search.
- Reduce irrelevant context using optimized reranking and adaptive context selection.
- Generate grounded answers with document citations and PDF page references.
- Evaluate retrieval effectiveness, token consumption, and response latency.
- Develop an intuitive conversational interface for insurance document research.

## Project Workflow

![Insurance Document Intelligence Workflow](static/workflow.png)

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core application development |
| PyMuPDF | PDF extraction and document processing |
| Pandas | Data processing and analysis |
| NumPy | Numerical operations |
| Matplotlib | Evaluation and visualization |
| OpenAI Embeddings | Semantic document representation |
| GPT-4.1-mini | Grounded answer generation |
| ChromaDB | Persistent vector storage |
| BM25 | Keyword-based retrieval |
| Reciprocal Rank Fusion | Hybrid retrieval |
| Sentence Transformers | Cross-encoder reranking |
| Tiktoken | Token counting and context optimization |
| Gradio | Conversational web interface |
| CSS | Custom Carbon dark interface |

## Steps Followed

### 1. Data Collection and Analysis

Collected three Standard Flood Insurance Policy documents from FEMA's National Flood Insurance Program.

| Policy Document | PDF Pages |
|---|---:|
| Dwelling Form | 32 |
| General Property Form | 29 |
| Residential Condominium Building Association Policy | 30 |
| **Total** | **91** |

Analyzed the documents to understand their structure, coverage provisions, exclusions, deductibles, conditions, and formatting characteristics.

The collected documents contained approximately 36,521 words.

### 2. Document Extraction and Preprocessing

Developed a column-aware PDF extraction approach to improve the processing of multi-column insurance documents.

Preserved document identifiers, policy names, section hierarchy, PDF page references, and block-level metadata to support traceable retrieval.

The document processing pipeline identified 1,752 text blocks and 31 refined section headings.

### 3. Document Chunking

Implemented and compared two document chunking approaches.

- Fixed-size chunking for baseline semantic retrieval.
- Structure-aware chunking to preserve insurance policy sections and their associated provisions.

| Metric | Fixed-Size | Structure-Aware |
|---|---:|---:|
| Document chunks | 106 | 540 |
| Total tokens | 54,278 | 66,047 |

Structure-aware chunking incorporated policy hierarchy and contextual metadata to improve the identification of relevant insurance provisions.

### 4. Embedding Generation and Vector Storage

Generated document embeddings using OpenAI's `text-embedding-3-small` model with 1,536-dimensional vector representations.

Stored 646 baseline and structure-aware document chunks in persistent ChromaDB collections to support semantic retrieval.

### 5. Baseline RAG Implementation

Developed a baseline semantic retrieval pipeline using vector similarity search.

Evaluated the baseline across questions involving coverage, exclusions, deductibles, policy conditions, and insufficient evidence.

The baseline established a reference for comparing retrieval quality, context consumption, and response latency.

### 6. Hybrid Retrieval

Combined semantic retrieval with BM25 keyword search to capture both conceptual similarity and exact insurance terminology.

Used Reciprocal Rank Fusion (RRF) to combine ranked results from both retrieval methods.

Implemented policy identification to prioritize documents relevant to the user's question.

### 7. Section-Aware Candidate Recovery

Developed a section-aware retrieval mechanism to identify relevant policy provisions that might be missed by conventional similarity-based retrieval.

The mechanism prioritizes requested coverage sections and recovers additional candidates using document hierarchy.

This helps retrieve related clauses, limitations, and exclusions associated with the requested insurance provision.

### 8. Optimized Cross-Encoder Reranking

Implemented the `cross-encoder/ms-marco-MiniLM-L-6-v2` model to improve the relevance of retrieved passages.

Optimized the reranking process through:

- Query normalization.
- Overlapping passage windows.
- Maximum-window relevance scoring.
- Hierarchy-aware ranking.
- Section-specific candidate prioritization.

The overlapping-window approach reduces the risk of losing relevant information through cross-encoder input truncation.

### 9. Adaptive Context Selection

Implemented adaptive context selection to balance evidence completeness and language model token consumption.

Configured a maximum context budget of 2,200 tokens and a maximum of 12 selected chunks.

The selection mechanism prioritizes directly relevant policy provisions before incorporating supporting evidence.

### 10. Grounded Answer Generation

Integrated GPT-4.1-mini to generate answers using retrieved policy evidence.

Implemented source identifiers, document references, PDF page citations, and citation ID validation.

The system also instructs the language model to acknowledge insufficient evidence rather than generate unsupported policy interpretations.

### 11. Retrieval Evaluation and Optimization

Compared multiple retrieval strategies using a Coverage A question from the Standard Flood Insurance Policy Dwelling Form.

| Retrieval Strategy | Chunks | Context Tokens | Policy Consistency |
|---|---:|---:|---:|
| Baseline Semantic | 5 | 2,678 | 40% |
| Structure-Aware Semantic | 5 | 1,444 | 100% |
| BM25 Keyword | 5 | 1,185 | 100% |
| Hybrid RRF Candidate Pool | 15 | 4,024 | 100% |
| Standard Cross-Encoder | 5 | 1,235 | 100% |
| Optimized Cross-Encoder | 11 | 2,146 | 100% |

For this evaluation question, the optimized retrieval pipeline achieved:

- 100% policy consistency.
- 100% structural completeness against the identified relevant coverage chunks.
- 19.87% context token reduction compared with baseline semantic retrieval.
- 51.36% token reduction between the expanded candidate pool and final selected context.

These results represent a targeted retrieval evaluation rather than an aggregate answer-accuracy benchmark.

### 12. Uploaded Document Processing

Extended the application to support user-uploaded insurance PDF documents.

Implemented column-aware extraction, coverage-aware chunking, semantic retrieval, BM25 search, hybrid ranking, section recovery, cross-encoder reranking, and adaptive context selection for uploaded documents.

Compared the original uploaded-document retrieval approach with the optimized implementation.

| Metric | Original | Optimized |
|---|---:|---:|
| Total generation tokens | 2,498 | 3,041 |
| Valid citation IDs | 2 | 5 |
| Invalid citation IDs | 0 | 0 |
| Cited PDF pages | 10 | 5, 6, 7 |

The optimized implementation retrieved more relevant Coverage A provisions, although it required additional processing and token consumption.

### 13. Conversational Web Interface

Developed a custom Carbon dark conversational interface using Gradio and CSS.

The application supports:

- Built-in FEMA policy search.
- Multiple PDF attachments.
- Suggested insurance questions.
- Conversational answer presentation.
- Supporting policy citations.
- PDF page references.
- Expandable technical performance metrics.
- New conversation functionality.

## Application Screenshots

### Welcome Screen

![Welcome Screen](static/screenshots/welcome_screen.jpeg)

### FEMA Policy Search

![FEMA Policy Search](static/screenshots/fema_policy_search.jpeg)

### Uploaded Policy Search

![Uploaded Policy Search](static/screenshots/uploaded_policy_search.jpeg)

### Supporting Policy Evidence

![Supporting Policy Evidence](static/screenshots/supporting_evidence.jpeg)

### Performance Metrics

![Performance Metrics](static/screenshots/performance_metrics.jpeg)

## Application Performance

The following results were recorded during an uploaded-document query concerning detached garage coverage under the Dwelling Form.

| Metric | Result |
|---|---:|
| Uploaded document chunks | 87 |
| Section matches | 12 |
| Selected direct matches | 9 |
| Retrieved context tokens | 2,191 |
| Context budget utilization | 99.59% |
| Input tokens | 2,730 |
| Output tokens | 224 |
| Total tokens | 2,954 |
| Valid citation IDs | 2 |
| Invalid citation IDs | 0 |
| Retrieval latency | 3.19 seconds |
| Generation latency | 3.33 seconds |
| End-to-end latency | 6.52 seconds |

These measurements represent an individual application execution. Performance may vary depending on document size, query complexity, hardware, and API response times.

## Installation and Usage

### 1. Clone the Repository

Clone the repository and navigate to the project directory.

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure the OpenAI API Key

Create a `.env` file in the project directory.

```env
OPENAI_API_KEY=your_openai_api_key
```

### 5. Prepare the Document Library

Run `01_Data_Collection_and_Analysis.ipynb` to prepare the document data, embeddings, vector database, and baseline evaluation artifacts if they are not already available.

### 6. Run the Advanced RAG Notebook

Open and execute:

```text
02_Insurance_RAG.ipynb
```

### 7. Launch the Application

```bash
python app.py
```

Open the local URL displayed in the terminal.

## Limitations and Future Improvements

- Scanned PDFs requiring OCR are not currently supported.
- Uploaded-document section detection relies on document structure and extraction heuristics.
- Conversation history is displayed, but each question is retrieved independently.
- Uploaded-document embeddings are regenerated for subsequent questions.
- Uploaded-document text is processed through external OpenAI APIs.
- Valid citation IDs do not guarantee factual correctness or complete evidence support.
- Additional evaluation is required across diverse insurance documents and question categories.

Future improvements include OCR integration, embedding caching, contextual conversational retrieval, claim-level citation verification, and broader retrieval evaluation.

## Conclusion

Insurance Document Intelligence demonstrates how structure-aware document processing and optimized retrieval techniques can improve access to complex insurance policy information.

By combining semantic search, BM25, Reciprocal Rank Fusion, section-aware recovery, cross-encoder reranking, and adaptive context selection, the system improves policy-specific evidence retrieval while managing context consumption.

The project integrates these techniques into an accessible conversational interface that supports both indexed insurance policies and user-uploaded documents.

The system is intended for informational and educational purposes and does not provide binding insurance coverage determinations.

## Files for GitHub

| File or Directory | Description |
|---|---|
| `01_Data_Collection_and_Analysis.ipynb` | Data collection, preprocessing, chunking, indexing, and baseline evaluation |
| `02_Insurance_RAG.ipynb` | Advanced retrieval, optimization, evaluation, and interface |
| `app.py` | Standalone insurance document application |
| `requirements.txt` | Project dependencies |
| `static/style.css` | Carbon dark interface styling |
| `static/workflow.png` | Project workflow diagram |
| `static/workflow.svg` | Scalable workflow diagram |
| `static/screenshots/` | Application demonstration screenshots |
| `data/` | Insurance documents and required data artifacts |
| `.gitignore` | Repository exclusion configuration |
| `README.md` | Project documentation |
