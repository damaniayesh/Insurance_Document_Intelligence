import os
import json
import re
import time
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import chromadb
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


import gradio as gr

PROJECT_ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data/processed/advanced_chunks.jsonl").exists()), Path.cwd())
PROCESSED_DIR = PROJECT_ROOT / "data/processed"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
EVALUATION_DIR.mkdir(exist_ok=True)
load_dotenv(PROJECT_ROOT / ".env")
openai_client = OpenAI()
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
GENERATION_MODEL = "gpt-4.1-mini"
TOP_K = 5
MAX_OUTPUT_TOKENS = 800

advanced_chunks_df = pd.read_json(PROCESSED_DIR / "advanced_chunks.jsonl", lines=True, convert_dates=False)
tokenizer = tiktoken.encoding_for_model(EMBEDDING_MODEL)
advanced_chunks_df["token_count"] = advanced_chunks_df["retrieval_text"].apply(lambda text: len(tokenizer.encode(text, disallowed_special=())))
chroma_client = chromadb.PersistentClient(path=str(PROJECT_ROOT / "data/vector_db"))
advanced_collection = chroma_client.get_collection("insurance_advanced", embedding_function=None)

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_BATCH_SIZE = 16
reranker = CrossEncoder(RERANKER_MODEL, max_length=512, device="cpu")

POLICY_ALIASES = {
    "SFIP_001": [
        "sfip_001",
        "dwelling form",
        "dwelling policy"
    ],
    "SFIP_002": [
        "sfip_002",
        "general property form",
        "general property policy"
    ],
    "SFIP_003": [
        "sfip_003",
        "rcbap",
        "residential condominium building association policy",
        "condominium association policy"
    ]
}

def identify_requested_policies(question):
    normalized_question = " ".join(question.lower().split())

    matched_policies = []

    for document_id, aliases in POLICY_ALIASES.items():
        for alias in aliases:
            pattern = (r"(?<!\w)" + re.escape(alias) + r"(?!\w)")

            if re.search(pattern, normalized_question):
                matched_policies.append(document_id)

                break
    return matched_policies

def create_policy_filter(document_ids):
    if not document_ids:
        return None

    if len(document_ids) == 1:
        return {
            "document_id": document_ids[0]
        }
    return {
        "document_id": {
            "$in": document_ids
        }
    }

def embed_query(question):
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    start_time = time.perf_counter()

    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[question],
        dimensions=EMBEDDING_DIMENSIONS
    )
    return response.data[0].embedding, {
        "query_embedding_tokens": (
            response.usage.prompt_tokens
        ),
        "query_embedding_latency": round(
            time.perf_counter() - start_time, 4
        )
    }

def advanced_semantic_retrieve(
    question,
    top_k=TOP_K,
    query_embedding=None,
    document_ids=None
):
    if top_k < 1:
        raise ValueError("top_k must be positive.")

    start_time = time.perf_counter()

    if document_ids is None:
        document_ids = identify_requested_policies(question)

    embedding_metrics = {
        "query_embedding_tokens": 0,
        "query_embedding_latency": 0
    }

    if query_embedding is None:
        query_embedding, embedding_metrics = (embed_query(question))

    metadata_filter = create_policy_filter(document_ids)

    query_parameters = {
        "query_embeddings": [query_embedding],
        "n_results": min(top_k, advanced_collection.count()),
        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    if metadata_filter:
        query_parameters["where"] = metadata_filter

    search_start = time.perf_counter()

    results = advanced_collection.query(**query_parameters)

    search_latency = (time.perf_counter() - search_start)

    retrieved_chunks = []

    for rank, (
        chunk_id,
        text,
        metadata,
        distance
    ) in enumerate(
        zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ),
        start=1
    ):
        retrieved_chunks.append({
            "rank": rank,
            "chunk_id": chunk_id,
            "document_id": metadata["document_id"],
            "document_name": metadata["document_name"],
            "policy_type": metadata["policy_type"],
            "filename": metadata["filename"],
            "text": text,
            "hierarchy_context": metadata[
                "hierarchy_context"
            ],
            "pdf_pages": json.loads(
                metadata["pdf_pages"]
            ),
            "printed_pages": json.loads(
                metadata["printed_pages"]
            ),
            "block_references": json.loads(metadata["block_references"]),
            "cosine_distance": float(distance),
            "similarity_score": 1 - float(distance),
            "token_count": metadata["token_count"]
        })

    metrics = {
        **embedding_metrics,
        "collection": advanced_collection.name,
        "identified_policies": document_ids,
        "requested_top_k": top_k,
        "retrieved_chunks": len(retrieved_chunks),
        "retrieved_context_tokens": sum(chunk["token_count"] for chunk in retrieved_chunks),
        "vector_search_latency": round(
            search_latency, 4
        ),
        "total_retrieval_latency": round(
            time.perf_counter() - start_time, 4
        )
    }
    return retrieved_chunks, metrics

def tokenize_for_bm25(text):
    return re.findall(r"[a-z0-9]+(?:[.,-][a-z0-9]+)*", text.lower())


bm25_corpus = (
    advanced_chunks_df
    .reset_index(drop=True)
    .copy()
)

bm25_tokenized_corpus = [
    tokenize_for_bm25(text)
    for text in bm25_corpus["retrieval_text"]
]

bm25_start = time.perf_counter()

bm25_index = BM25Okapi(
    bm25_tokenized_corpus
)

bm25_indexing_latency = (
    time.perf_counter() - bm25_start
)

def bm25_retrieve(
    question,
    top_k=TOP_K,
    document_ids=None
):
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be positive.")

    start_time = time.perf_counter()

    if document_ids is None:
        document_ids = identify_requested_policies(question)

    query_tokens = tokenize_for_bm25(question)

    scores = bm25_index.get_scores(query_tokens)

    candidates = bm25_corpus.copy()

    candidates["bm25_score"] = scores

    if document_ids:
        candidates = candidates[
            candidates["document_id"].isin(document_ids)
        ]

    candidates = candidates[
        candidates["bm25_score"] > 0
    ]

    candidates = (candidates.sort_values("bm25_score", ascending=False) .head(top_k))

    retrieved_chunks = []

    for rank, (_, row) in enumerate(
        candidates.iterrows(),
        start=1
    ):
        retrieved_chunks.append({
            "rank": rank,
            "chunk_id": row["chunk_id"],
            "document_id": row["document_id"],
            "document_name": row["document_name"],
            "policy_type": row["policy_type"],
            "filename": row["filename"],
            "text": row["retrieval_text"],
            "hierarchy_context": row[
                "hierarchy_context"
            ],
            "pdf_pages": row["pdf_pages"],
            "printed_pages": row["printed_pages"],
            "block_references": row["block_references"],
            "token_count": int(row["token_count"]),
            "bm25_score": float(row["bm25_score"])
        })

    metrics = {
        "retrieval_method": "BM25",
        "identified_policies": document_ids,
        "requested_top_k": top_k,
        "retrieved_chunks": len(retrieved_chunks),
        "retrieved_context_tokens": sum(chunk["token_count"] for chunk in retrieved_chunks),
        "bm25_latency": round(time.perf_counter() - start_time, 4)
    }
    return retrieved_chunks, metrics

# Configure hybrid retrieval and implement the RRF ranking function.

SEMANTIC_CANDIDATE_K = 15
BM25_CANDIDATE_K = 15
HYBRID_CANDIDATE_K = 15
RRF_K = 60

def reciprocal_rank_fusion(
    semantic_results,
    keyword_results,
    top_k=HYBRID_CANDIDATE_K,
    k=RRF_K
):
    fused_chunks = {}

    retrieval_methods = {
        "semantic": semantic_results,
        "bm25": keyword_results
    }

    for method, results in retrieval_methods.items():
        for rank, chunk in enumerate(results, start=1):
            chunk_id = chunk["chunk_id"]

            if chunk_id not in fused_chunks:
                fused_chunks[chunk_id] = {
                    **chunk,
                    "rrf_score": 0.0,
                    "semantic_rank": None,
                    "bm25_rank": None,
                    "retrieval_methods": []
                }

            record = fused_chunks[chunk_id]

            record["rrf_score"] += 1 / (k + rank)

            record[f"{method}_rank"] = rank

            record["retrieval_methods"].append(method)

            if method == "semantic":
                record["similarity_score"] = (chunk["similarity_score"])

            else:
                record["bm25_score"] = (chunk["bm25_score"])

    ranked_chunks = sorted(
        fused_chunks.values(),
        key=lambda chunk: (-chunk["rrf_score"], chunk["chunk_id"])
    )[:top_k]

    for rank, chunk in enumerate(ranked_chunks, start=1):
        chunk["rank"] = rank
    return ranked_chunks

# Combine our existing semantic and BM25 retrieval functions into a single hybrid retrieval pipeline.

def hybrid_retrieve(
    question,
    semantic_k=SEMANTIC_CANDIDATE_K,
    bm25_k=BM25_CANDIDATE_K,
    top_k=HYBRID_CANDIDATE_K,
    document_ids=None
):
    start_time = time.perf_counter()

    if document_ids is None:
        document_ids = identify_requested_policies(question)

    query_embedding, embedding_metrics = (embed_query(question))

    semantic_results, semantic_metrics = (
        advanced_semantic_retrieve(
            question=question,
            top_k=semantic_k,
            query_embedding=query_embedding,
            document_ids=document_ids
        )
    )

    keyword_results, keyword_metrics = (
        bm25_retrieve(question=question, top_k=bm25_k, document_ids=document_ids)
    )

    fusion_start = time.perf_counter()

    hybrid_results = reciprocal_rank_fusion(semantic_results, keyword_results, top_k=top_k)

    fusion_latency = (time.perf_counter() - fusion_start)

    semantic_ids = {
        chunk["chunk_id"]
        for chunk in semantic_results
    }

    keyword_ids = {
        chunk["chunk_id"]
        for chunk in keyword_results
    }

    metrics = {
        **embedding_metrics,
        "collection": advanced_collection.name,
        "identified_policies": document_ids,
        "semantic_candidates": len(semantic_results),
        "bm25_candidates": len(keyword_results),
        "common_candidates": len(
            semantic_ids & keyword_ids
        ),
        "unique_candidates": len(
            semantic_ids | keyword_ids
        ),
        "retrieved_chunks": len(hybrid_results),
        "retrieved_context_tokens": sum(chunk["token_count"] for chunk in hybrid_results),
        "vector_search_latency": semantic_metrics[
            "vector_search_latency"
        ],
        "bm25_latency": keyword_metrics[
            "bm25_latency"
        ],
        "fusion_latency": round(
            fusion_latency, 4
        ),
        "total_retrieval_latency": round(
            time.perf_counter() - start_time, 4
        )
    }
    return hybrid_results, metrics

def identify_requested_coverages(question):
    # Extract explicitly mentioned coverage categories
    matches = re.findall(r"\bCoverage\s+([A-D])\b", question, flags=re.IGNORECASE)
    return list(dict.fromkeys(
        coverage.upper()
        for coverage in matches
    ))

def identify_chunk_coverage(hierarchy_context):
    # Handle missing hierarchy information
    if not isinstance(hierarchy_context, str):
        return None

    # Inspect individual hierarchy levels
    hierarchy_levels = hierarchy_context.split(">")

    for level in hierarchy_levels:
        match = re.match(r"^\s*([A-D])\.\s*Coverage\s+([A-D])\b", level, flags=re.IGNORECASE)

        if match and match.group(1).upper() == match.group(2).upper():
            return match.group(2).upper()
    return None

def select_section_aware_candidates(question, hybrid_candidates):
    start_time = time.perf_counter()

    # Identify requested policies and coverage categories
    requested_policies = identify_requested_policies(question)
    requested_coverages = identify_requested_coverages(question)

    # Preserve general hybrid retrieval for non-coverage questions
    if not requested_coverages:
        return hybrid_candidates, {
            "requested_coverages": [],
            "section_aware_retrieval": False,
            "total_candidates": len(hybrid_candidates)
        }

    # Search the complete structure-aware dataset
    eligible_chunks = advanced_chunks_df.copy()

    # Restrict candidates to requested policies when identified
    if requested_policies:
        eligible_chunks = eligible_chunks[
            eligible_chunks["document_id"].isin(requested_policies)
        ].copy()

    # Identify the actual coverage associated with each chunk
    eligible_chunks["coverage_category"] = (
        eligible_chunks["hierarchy_context"]
        .apply(identify_chunk_coverage)
    )

    # Select direct coverage matches
    direct_matches = eligible_chunks[
        eligible_chunks["coverage_category"].isin(requested_coverages)
    ]

    # Preserve existing hybrid candidates and their retrieval scores
    candidate_map = {
        chunk["chunk_id"]: {
            **chunk,
            "coverage_category": identify_chunk_coverage(chunk.get("hierarchy_context")),
            "candidate_origin": "hybrid"
        }
        for chunk in hybrid_candidates
    }

    # Add relevant provisions missing from hybrid retrieval
    added_candidates = 0

    for chunk in direct_matches.to_dict("records"):
        chunk_id = chunk["chunk_id"]

        if chunk_id in candidate_map:
            candidate_map[chunk_id]["candidate_origin"] = ("hybrid_and_section")

        else:
            candidate_map[chunk_id] = {
                **chunk,
                "candidate_origin": "section",
                "rrf_score": 0.0,
                "semantic_rank": None,
                "bm25_rank": None,
                "retrieval_methods": ["section"]
            }

            added_candidates += 1

    # Mark direct coverage matches
    candidates = list(candidate_map.values())

    for chunk in candidates:
        chunk["direct_coverage_match"] = (chunk["coverage_category"] in requested_coverages)

    # Calculate candidate selection metrics
    metrics = {
        "requested_policies": requested_policies,
        "requested_coverages": requested_coverages,
        "section_aware_retrieval": True,
        "original_hybrid_candidates": len(hybrid_candidates),
        "available_section_chunks": len(direct_matches),
        "additional_section_candidates": added_candidates,
        "total_candidates": len(candidates),
        "direct_coverage_candidates": sum(chunk["direct_coverage_match"] for chunk in candidates),
        "candidate_context_tokens": sum(chunk["token_count"] for chunk in candidates),
        "selection_latency": round(time.perf_counter() - start_time, 4)
    }
    return candidates, metrics

# Window-based reranking configuration

RERANK_WINDOW_OVERLAP = 64

POLICY_TITLE_PATTERNS = [
    r"\bStandard Flood Insurance Policy\b",
    r"\bResidential Condominium Building Association Policy\b",
    r"\bGeneral Property Form\b",
    r"\bDwelling Form\b",
    r"\bRCBAP\b",
    r"\bSFIP\b"
]

def normalize_reranking_query(question):
    normalized_question = question

    # Remove policy titles only when a policy has been identified
    if identify_requested_policies(question):
        for pattern in POLICY_TITLE_PATTERNS:
            normalized_question = re.sub(pattern, "", normalized_question, flags=re.IGNORECASE)

    # Remove redundant whitespace
    normalized_question = re.sub(
        r"\s+",
        " ",
        normalized_question
    ).strip()

    # Remove trailing connectors left after policy-title removal
    normalized_question = re.sub(
        r"\s+(?:of|under|in|for)\s*(?:the)?\s*[?.]?$",
        "",
        normalized_question,
        flags=re.IGNORECASE
    ).strip()

    # Preserve the original question if normalization removes everything
    return normalized_question or question

def create_reranking_windows(
    question,
    passage,
    overlap=RERANK_WINDOW_OVERLAP
):
    # Use the cross-encoder's tokenizer
    tokenizer = reranker.tokenizer

    # Calculate query token requirements
    query_tokens = tokenizer.encode(question, add_special_tokens=False)

    special_tokens = tokenizer.num_special_tokens_to_add(pair=True)

    # Calculate available passage token capacity
    passage_capacity = (reranker.max_length - len(query_tokens) - special_tokens)

    if passage_capacity <= 0:
        raise ValueError("The query exceeds the reranker's input capacity.")

    # Tokenize the complete passage without truncation
    passage_tokens = tokenizer.encode(
        passage,
        add_special_tokens=False,
        truncation=False,
        verbose=False
    )

    # Return short passages without splitting
    if len(passage_tokens) <= passage_capacity:
        return [passage]

    # Calculate effective overlap and stride
    effective_overlap = min(overlap, passage_capacity // 2)

    stride = passage_capacity - effective_overlap

    windows = []

    # Create overlapping passage windows
    for start in range(0, len(passage_tokens), stride):
        end = min(start + passage_capacity, len(passage_tokens))

        window_tokens = passage_tokens[start:end]

        window_text = tokenizer.decode(
            window_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )

        windows.append(window_text)

        if end == len(passage_tokens):
            break
    return windows

def score_candidate_windows(question, candidates):
    start_time = time.perf_counter()

    # Normalize the question
    normalized_question = normalize_reranking_query(question)

    tokenizer = reranker.tokenizer

    scoring_pairs = []
    window_chunk_ids = []
    window_counts = {}
    pair_token_lengths = []

    # Prepare candidate passages
    for chunk in candidates:
        chunk_id = chunk["chunk_id"]

        hierarchy = chunk.get("hierarchy_context")

        if not isinstance(hierarchy, str):
            hierarchy = ""

        # Construct consistent scoring text for all candidates
        passage = "\n".join(
            part for part in [
                hierarchy,
                chunk["text"]
            ]
            if part
        )

        # Generate overlapping passage windows
        windows = create_reranking_windows(question=normalized_question, passage=passage)

        window_counts[chunk_id] = len(windows)

        # Prepare query-passage pairs
        for window in windows:
            pair_tokens = tokenizer(
                normalized_question,
                window,
                truncation=False,
                verbose=False
            )["input_ids"]

            pair_length = len(pair_tokens)

            # Prevent silent truncation
            if pair_length > reranker.max_length:
                raise ValueError(
                    f"Window exceeds model capacity: "
                    f"{chunk_id} ({pair_length} tokens)"
                )

            scoring_pairs.append((normalized_question, window))

            window_chunk_ids.append(chunk_id)
            pair_token_lengths.append(pair_length)

    # Perform batch cross-encoder inference
    inference_start = time.perf_counter()

    window_scores = (
        reranker.predict(scoring_pairs, batch_size=RERANK_BATCH_SIZE, show_progress_bar=False)
        if scoring_pairs else []
    )

    inference_latency = (time.perf_counter() - inference_start)

    # Group window scores by original chunk
    chunk_scores = {}

    for chunk_id, score in zip(
        window_chunk_ids,
        window_scores
    ):
        chunk_scores.setdefault(
            chunk_id, []
        ).append(float(score))

    # Aggregate window-level scores
    scored_candidates = []

    for chunk in candidates:
        chunk_id = chunk["chunk_id"]

        scores = chunk_scores[chunk_id]

        scored_candidates.append({
            **chunk,
            "window_count": window_counts[chunk_id],
            "window_scores": scores,
            "reranker_score": max(scores),
            "mean_window_score": sum(scores) / len(scores)
        })

    # Calculate scoring metrics
    metrics = {
        "original_question": question,
        "normalized_question": normalized_question,
        "candidate_chunks": len(candidates),
        "evaluated_windows": len(scoring_pairs),
        "multi_window_candidates": sum(count > 1 for count in window_counts.values()),
        "maximum_pair_tokens": max(pair_token_lengths, default=0),
        "total_reranker_input_tokens": sum(pair_token_lengths),
        "truncated_windows": 0,
        "inference_latency": round(
            inference_latency, 4
        ),
        "total_scoring_latency": round(
            time.perf_counter() - start_time, 4
        )
    }
    return scored_candidates, metrics

# Adaptive context selection configuration

MAX_CONTEXT_TOKENS = 2200
MAX_CONTEXT_CHUNKS = 12

def hierarchy_aware_rank(question, scored_candidates):
    requested_coverages = identify_requested_coverages(question)

    requested_policies = identify_requested_policies(question)

    ranked_candidates = []

    for chunk in scored_candidates:
        coverage_category = identify_chunk_coverage(chunk.get("hierarchy_context"))

        direct_match = (
            coverage_category in requested_coverages
            and (not requested_policies or chunk["document_id"] in requested_policies)
        )

        ranked_candidates.append({
            **chunk,
            "coverage_category": coverage_category,
            "direct_coverage_match": direct_match,
            "hierarchy_priority": int(direct_match)
        })

    # Prioritize structural relevance and cross-encoder scores
    ranked_candidates = sorted(
        ranked_candidates,
        key=lambda chunk: (
            -chunk["hierarchy_priority"],
            -chunk["reranker_score"],
            -chunk.get("rrf_score", 0.0),
            chunk["chunk_id"]
        )
    )

    # Assign hierarchy-aware ranks
    for rank, chunk in enumerate(
        ranked_candidates,
        start=1
    ):
        chunk["hierarchy_rank"] = rank
    return ranked_candidates

def select_adaptive_context(
    ranked_candidates,
    max_context_tokens=MAX_CONTEXT_TOKENS,
    max_chunks=MAX_CONTEXT_CHUNKS
):
    start_time = time.perf_counter()

    selected_chunks = []
    skipped_chunks = []
    used_tokens = 0

    # Select ranked candidates within the context budget
    for chunk in ranked_candidates:
        chunk_tokens = int(chunk["token_count"])

        if len(selected_chunks) >= max_chunks:
            skipped_chunks.append({
                "chunk_id": chunk["chunk_id"],
                "reason": "chunk_limit"
            })

            continue

        if used_tokens + chunk_tokens > max_context_tokens:
            skipped_chunks.append({
                "chunk_id": chunk["chunk_id"],
                "reason": "token_budget"
            })

            continue

        selected_chunks.append({
            **chunk,
            "rank": len(selected_chunks) + 1
        })

        used_tokens += chunk_tokens

    # Calculate structural relevance statistics
    available_direct_matches = sum(chunk["direct_coverage_match"] for chunk in ranked_candidates)

    selected_direct_matches = sum(chunk["direct_coverage_match"] for chunk in selected_chunks)

    candidate_tokens = sum(chunk["token_count"] for chunk in ranked_candidates)

    # Calculate context selection metrics
    metrics = {
        "available_candidates": len(ranked_candidates),
        "selected_chunks": len(selected_chunks),
        "skipped_chunks": len(skipped_chunks),
        "available_direct_matches": available_direct_matches,
        "selected_direct_matches": selected_direct_matches,
        "selected_supporting_candidates": (len(selected_chunks) - selected_direct_matches),
        "structural_completeness_pct": round(
            selected_direct_matches
            / available_direct_matches * 100, 2
        ) if available_direct_matches else None,
        "direct_coverage_pct": round(
            selected_direct_matches
            / len(selected_chunks) * 100, 2
        ) if selected_chunks else 0.0,
        "candidate_context_tokens": candidate_tokens,
        "selected_context_tokens": used_tokens,
        "maximum_context_tokens": max_context_tokens,
        "remaining_context_tokens": (
            max_context_tokens - used_tokens
        ),
        "budget_utilization_pct": round(
            used_tokens / max_context_tokens * 100, 2
        ),
        "context_token_reduction_pct": round(
            (1 - used_tokens / candidate_tokens) * 100, 2
        ) if candidate_tokens else 0.0,
        "context_selection_latency": round(
            time.perf_counter() - start_time, 4
        )
    }
    return selected_chunks, metrics, skipped_chunks

def optimized_rerank(
    question,
    hybrid_candidates,
    max_context_tokens=MAX_CONTEXT_TOKENS,
    max_chunks=MAX_CONTEXT_CHUNKS
):
    start_time = time.perf_counter()

    # Step 1: Section-aware candidate selection
    candidates, selection_metrics = (
        select_section_aware_candidates(
            question=question,
            hybrid_candidates=hybrid_candidates
        )
    )

    # Step 2: Window-based cross-encoder scoring
    scored_candidates, scoring_metrics = (
        score_candidate_windows(
            question=question,
            candidates=candidates
        )
    )

    # Step 3: Hierarchy-aware ranking
    ranking_start = time.perf_counter()

    ranked_candidates = hierarchy_aware_rank(question=question, scored_candidates=scored_candidates)

    ranking_latency = (time.perf_counter() - ranking_start)

    # Step 4: Adaptive context selection
    selected_chunks, context_metrics, skipped_chunks = (
        select_adaptive_context(
            ranked_candidates=ranked_candidates,
            max_context_tokens=max_context_tokens,
            max_chunks=max_chunks
        )
    )

    # Consolidate pipeline metrics
    metrics = {
        "candidate_selection": selection_metrics,
        "window_scoring": scoring_metrics,
        "context_selection": context_metrics,
        "hierarchy_ranking_latency": round(
            ranking_latency, 4
        ),
        "total_optimization_latency": round(
            time.perf_counter() - start_time, 4
        )
    }
    return selected_chunks, metrics, skipped_chunks

SYSTEM_PROMPT = """
You are an insurance document intelligence system.

Answer questions using only the supplied insurance policy evidence.

Follow these rules:

1. Use only information supported by the provided evidence.
2. Preserve important coverage conditions, exclusions,
   limitations, deductibles, and numerical values.
3. Do not combine provisions from different insurance policies
   unless the question explicitly requests a comparison.
4. Cite supporting sources using their assigned identifiers,
   such as [S1] or [S2].
5. If the evidence is insufficient, clearly state that the
   available policy content does not establish the answer.
6. Do not invent policy terms, coverage amounts, or citations.
7. Provide a clear, concise, and professionally structured answer.
8. Distinguish general policy information from a final
   determination of insurance coverage.
"""

def construct_rag_context(retrieved_chunks):
    context_blocks = []

    source_mapping = {}

    for index, chunk in enumerate(
        retrieved_chunks,
        start=1
    ):
        source_id = f"S{index}"

        pdf_pages = ", ".join(map(str, chunk["pdf_pages"]))

        printed_pages = ", ".join(
            map(str, chunk["printed_pages"])
        ) or "Not available"

        context_block = (
            f"[{source_id}]\n"
            f"Document: {chunk['document_name']}\n"
            f"Document ID: {chunk['document_id']}\n"
            f"PDF Pages: {pdf_pages}\n"
            f"Printed Pages: {printed_pages}\n"
            f"Policy Evidence:\n{chunk['text']}"
        )

        context_blocks.append(context_block)

        source_mapping[source_id] = {
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "document_name": chunk["document_name"],
            "filename": chunk["filename"],
            "pdf_pages": chunk["pdf_pages"],
            "printed_pages": chunk["printed_pages"],
            "block_references": chunk["block_references"]
        }

    context = "\n\n---\n\n".join(context_blocks)
    return context, source_mapping

def construct_rag_prompt(question, retrieved_chunks):
    context, source_mapping = construct_rag_context(retrieved_chunks)

    user_prompt = (
        f"Insurance Policy Evidence:\n\n"
        f"{context}\n\n"
        f"Question:\n{question}\n\n"
        f"Answer the question using the supplied evidence "
        f"and include supporting source citations."
    )
    return user_prompt, source_mapping

def generate_grounded_answer(
    question,
    retrieved_chunks,
    model=GENERATION_MODEL
):
    if not retrieved_chunks:
        return {
            "answer": ("Insufficient policy evidence was retrieved " "to answer the question."),
            "citations": [],
            "invalid_citations": [],
            "metrics": {
                "model": model,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "generation_latency": 0,
                "valid_citation_count": 0,
                "invalid_citation_count": 0
            }
        }

    user_prompt, source_mapping = construct_rag_prompt(question, retrieved_chunks)

    start_time = time.perf_counter()

    response = openai_client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0,
        max_completion_tokens=MAX_OUTPUT_TOKENS
    )

    generation_latency = (time.perf_counter() - start_time)

    answer = response.choices[0].message.content or ""

    citation_groups = re.findall(r"\[((?:S\d+\s*[,;]\s*)*S\d+)\]", answer)

    cited_sources = list(
        dict.fromkeys(
        source_id
        for group in citation_groups
        for source_id in re.findall(r"S\d+", group)
        )
    )

    valid_citations = [
        {
            "source_id": source_id,
            **source_mapping[source_id]
        }
        for source_id in cited_sources
        if source_id in source_mapping
    ]

    invalid_citations = [
        source_id
        for source_id in cited_sources
        if source_id not in source_mapping
    ]

    metrics = {
        "model": model,
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
        "generation_latency": round(generation_latency, 4),
        "valid_citation_count": len(valid_citations),
        "invalid_citation_count": len(invalid_citations),
        "finish_reason": response.choices[0].finish_reason
    }
    return {
        "answer": answer,
        "citations": valid_citations,
        "invalid_citations": invalid_citations,
        "metrics": metrics
    }

def advanced_rag(question):
    start = time.perf_counter()
    candidates, retrieval = hybrid_retrieve(question)
    chunks, optimization, _ = optimized_rerank(question, candidates)
    chunks = [{**c, "text": c.get("retrieval_text") or c["text"]} for c in chunks]
    retrieval_latency = time.perf_counter() - start
    generated = generate_grounded_answer(question, chunks)
    return {"strategy": "Advanced RAG", "question": question,
            "answer": generated["answer"], "citations": generated["citations"],
            "invalid_citations": generated["invalid_citations"], "retrieved_chunks": chunks,
            "metrics": {**retrieval, **generated["metrics"],
                "retrieved_chunks": len(chunks),
                "retrieved_context_tokens": sum(c["token_count"] for c in chunks),
                "total_retrieval_latency": round(retrieval_latency, 4),
                "end_to_end_latency": round(time.perf_counter()-start, 4)},
            "optimization": optimization}

def uploaded_rag(question, files):
    import pymupdf
    start_time = time.perf_counter()
    chunks = []
    # Preserve coverage headings across pages and split at section boundaries.
    heading = re.compile(r"^\s*(?:([A-D])\.\s*)?Coverage\s+([A-D])\s*[-–—:]\s*.+", re.I)
    major = re.compile(r"^\s*[IVX]+\.\s+[A-Z]")
    for index, path in enumerate(files):
        section = ""
        with pymupdf.open(path) as pdf:
            for page in pdf:
                # Read left and right columns separately when blocks occupy both halves.
                blocks = [b for b in page.get_text("blocks") if b[6] == 0]
                middle = page.rect.width / 2
                left = [b for b in blocks if b[2] <= middle + 12]
                right = [b for b in blocks if b[0] >= middle - 12 and b not in left]
                if len(left) >= 2 and len(right) >= 2:
                    wide = [b for b in blocks if b not in left and b not in right]
                    ordered = sorted(wide + left, key=lambda b: b[1]) + sorted(right, key=lambda b: b[1])
                else:
                    ordered = sorted(blocks, key=lambda b: (b[1], b[0]))
                groups = []
                lines = []
                for line in "\n".join(b[4] for b in ordered).splitlines():
                    match = heading.match(line)
                    if match or major.match(line):
                        if lines:
                            groups.append((section, "\n".join(lines)))
                        lines = []
                        section = f"{match.group(2).upper()}. Coverage {match.group(2).upper()}" if match else ""
                    lines.append(line)
                if lines:
                    groups.append((section, "\n".join(lines)))
                for group_index, (hierarchy, passage) in enumerate(groups):
                    tokens = tokenizer.encode(passage.strip(), disallowed_special=())
                    for offset in range(0, len(tokens), 280):
                        text = tokenizer.decode(tokens[offset:offset + 320])
                        text = (hierarchy + "\n" + text).strip()
                        if not text:
                            continue
                        chunks.append(dict(chunk_id=f"U{index}-{page.number}-{group_index}-{offset}",
                            document_id=f"U{index}", document_name=Path(path).name,
                            filename=Path(path).name, pdf_pages=[page.number + 1],
                            printed_pages=[], block_references=[], text=text,
                            hierarchy_context=hierarchy, token_count=len(tokenizer.encode(text, disallowed_special=()))))
                        if offset + 320 >= len(tokens):
                            break
    if not chunks:
        return "No extractable text found. Scanned PDFs require OCR.", pd.DataFrame(), {}
    # Use a temporary in-memory semantic index; never modify the FEMA collection.
    vectors = []
    for offset in range(0, len(chunks), 64):
        response = openai_client.embeddings.create(model=EMBEDDING_MODEL,
            dimensions=EMBEDDING_DIMENSIONS, input=[c["text"] for c in chunks[offset:offset + 64]])
        vectors.extend(item.embedding for item in sorted(response.data, key=lambda item: item.index))
    query_vector, embedding_metrics = embed_query(question)
    matrix = np.asarray(vectors)
    query_vector = np.asarray(query_vector)
    similarities = matrix @ query_vector / np.maximum(np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector), 1e-12)
    keyword_index = BM25Okapi([tokenize_for_bm25(c["text"]) for c in chunks])
    scores = keyword_index.get_scores(tokenize_for_bm25(question))
    semantic = [{**chunks[i], "similarity_score": float(similarities[i])} for i in np.argsort(-similarities)[:15]]
    keyword = [{**chunks[i], "bm25_score": float(scores[i])} for i in np.argsort(-scores)[:15]]
    candidates = reciprocal_rank_fusion(semantic, keyword)
    requested = identify_requested_coverages(question)
    direct = [c for c in chunks if identify_chunk_coverage(c["hierarchy_context"]) in requested]
    candidate_map = {c["chunk_id"]: c for c in candidates}
    for chunk in direct:
        candidate_map.setdefault(chunk["chunk_id"], chunk)
    scored, scoring = score_candidate_windows(question, list(candidate_map.values()))
    # Uploaded document IDs differ from the permanent FEMA policy IDs.
    for chunk in scored:
        chunk["direct_coverage_match"] = identify_chunk_coverage(chunk["hierarchy_context"]) in requested
    ranked = sorted(scored, key=lambda c: (-int(c["direct_coverage_match"]), -c["reranker_score"], -c.get("rrf_score", 0)))
    evidence, context, _ = select_adaptive_context(ranked)
    retrieval_latency = time.perf_counter() - start_time
    result = generate_grounded_answer(question, evidence)
    metrics = {**embedding_metrics, **result["metrics"], "uploaded_chunks": len(chunks),
        "section_matches": len(direct), "retrieved_context_tokens": context["selected_context_tokens"],
        "selected_direct_matches": context["selected_direct_matches"],
        "total_retrieval_latency": round(retrieval_latency, 4),
        "end_to_end_latency": round(time.perf_counter() - start_time, 4)}
    return result["answer"], pd.DataFrame(result["citations"]), metrics


def ask_insurance(question, files):
    if not question.strip():
        return "Enter a policy question.", pd.DataFrame(), {}
    if files:
        return uploaded_rag(question, files)
    result = advanced_rag(question)
    return result["answer"], pd.DataFrame(result["citations"]), result["metrics"]


carbon_css = (PROJECT_ROOT / "static" / "style.css").read_text(encoding="utf-8")

carbon_theme = gr.themes.Base(
    primary_hue="neutral",
    secondary_hue="neutral",
    neutral_hue="neutral"
).set(
    body_background_fill="#181818",
    body_background_fill_dark="#181818",
    body_text_color="#F2F2F2",
    body_text_color_dark="#F2F2F2",
    block_background_fill="#242424",
    block_background_fill_dark="#242424",
    block_border_color="#383838",
    block_border_color_dark="#383838",
    input_background_fill="#292929",
    input_background_fill_dark="#292929"
)

def format_sources(sources):
    if sources.empty:
        return "No supporting sources available."
    cards = ["### Supporting policy evidence"]
    for source in sources.to_dict("records"):
        pages = ", ".join(map(str, source.get("pdf_pages", []))) or "Not available"
        cards.append(f"**[{source['source_id']}] {source['document_name']}**  \nPDF page(s): {pages}")
    return "\n\n".join(cards)

def format_metrics(metrics):
    if not metrics:
        return "No performance metrics available."

    return "\n\n".join(
        f"**{key.replace('_', ' ').title()}:** {value}"
        for key, value in metrics.items()
    )

def update_documents(files):
    if files:
        names = "\n".join(f"- {Path(path).name}" for path in files)
        return (
            gr.update(visible=True),
            f"### Your documents\n\n{names}",
            "Searching uploaded documents"
        )

    return (
        gr.update(visible=False),
        "",
        "Searching the FEMA policy library"
    )

def respond(question, files, history):
    history = list(history or [])

    if not question or not question.strip():
        return question, gr.update(), gr.update(), gr.update()

    answer, citations, metrics = ask_insurance(question, files)

    source_mode = (
        "Uploaded policy documents"
        if files else "FEMA policy library"
    )

    response = (
        f"*Answer based on {source_mode}*\n\n"
        f"{answer}\n\n"
        f"{format_sources(citations)}\n\n"
        f"<details><summary>Technical details</summary>\n\n"
        f"{format_metrics(metrics)}\n\n</details>"
    )

    history.extend([
        {"role": "user", "content": question},
        {"role": "assistant", "content": response}
    ])

    return "", gr.update(value=history, visible=True), gr.update(visible=False), gr.update(visible=False)

def reset_chat():
    return (
        "", gr.update(value=[], visible=False), None, gr.update(visible=True),
        gr.update(visible=True), gr.update(visible=False),
        "", "Searching the FEMA policy library"
    )

with gr.Blocks(
    title="Insurance Document Intelligence",
    theme=carbon_theme,
    css=carbon_css
) as demo:

    with gr.Row(elem_id="app-header"):
        gr.Markdown(
            "# Insurance Document Intelligence\n"
            "Your policies, made clearer."
        )
        new_chat = gr.Button(
            "＋ New chat",
            scale=0,
            elem_id="new-chat-button"
        )

    with gr.Column() as welcome:
        gr.Markdown(
            "# Insurance made understandable.\n"
            "Understand what's covered, what's excluded, "
            "and what your policy actually says.",
            elem_id="welcome-section"
        )

        with gr.Row():
            with gr.Column(elem_classes=["policy-card"]):
                gr.Markdown(
                    "### Explore existing policies\n\n"
                    "Search our built-in FEMA flood insurance library.\n\n"
                    "**3 policies · 91 pages**"
                )
                library_button = gr.Button("Explore policies")

            with gr.Column(elem_classes=["policy-card"]):
                gr.Markdown(
                    "### Understand your own policy\n\n"
                    "Upload insurance documents and ask questions about them.\n\n"
                    "**Supports multiple PDFs**"
                )

    conversation = gr.Chatbot(
        type="messages",
        label="Conversation",
        show_label=False,
        visible=False,
        height=720,
        elem_id="conversation"
    )

    with gr.Column(
        visible=False,
        elem_id="uploaded-documents"
    ) as document_panel:
        document_summary = gr.Markdown()

    with gr.Column(elem_id="message-composer"):
        question = gr.Textbox(
            placeholder="Ask a question about your insurance policy...",
            show_label=False,
            lines=2,
            elem_id="question-input"
        )

        with gr.Row():
            files = gr.UploadButton(
                "📎 Attach PDFs",
                file_types=[".pdf"],
                file_count="multiple",
                type="filepath",
                scale=0,
                elem_id="attach-button"
            )

            source_status = gr.Markdown(
                "Searching the FEMA policy library"
            )

            send = gr.Button(
                "↑",
                scale=0,
                elem_id="send-button"
            )

    with gr.Column() as suggestion_panel:
        gr.Markdown(
            "NOT SURE WHERE TO START?",
            elem_id="suggestion-heading"
        )

        suggestions = [
            ("What is covered?",
             "What property is covered under Coverage A of the Dwelling Form?"),
            ("What is not covered?",
             "What are the major exclusions under the Dwelling Form?"),
            ("How do deductibles work?",
             "How do deductibles apply under the Dwelling Form?"),
            ("Compare policies",
             "How does building coverage differ between the Dwelling Form and General Property Form?")
        ]

        with gr.Row():
            for label, prompt in suggestions:
                button = gr.Button(
                    label,
                    elem_classes=["suggestion-button"]
                )
                button.click(
                    lambda text=prompt: text,
                    outputs=question,
                    queue=False
                )

    gr.Markdown(
        "Grounded in policy documents. Designed for informational "
        "purposes only. Not a coverage determination.",
        elem_id="app-footer"
    )

    files.upload(
        update_documents,
        inputs=files,
        outputs=[document_panel, document_summary, source_status]
    )

    library_button.click(
        lambda: (None, gr.update(visible=False), "",
                 "Searching the FEMA policy library"),
        outputs=[files, document_panel, document_summary, source_status]
    )

    send.click(
        respond,
        inputs=[question, files, conversation],
        outputs=[question, conversation, welcome, suggestion_panel]
    )

    question.submit(
        respond,
        inputs=[question, files, conversation],
        outputs=[question, conversation, welcome, suggestion_panel]
    )

    new_chat.click(
        reset_chat,
        outputs=[
            question, conversation, files, welcome,
            suggestion_panel, document_panel,
            document_summary, source_status
        ]
    )

if __name__ == "__main__":
    demo.launch()
