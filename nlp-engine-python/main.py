import os
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from pipeline import (
    compute_criterion_weights,
    compute_textrank_weights,
    compute_tfidf_weights,
    evaluate_discrimination,
    extract_lda_topics,
    preprocess_reviews,
    topsis_rank,
)

app = FastAPI(
    title="Review-to-Ranking Decision Engine",
    version="1.0.0",
    description="Applied NLP (LDA, TextRank, Word2Vec/SBERT) + SWARA-TOPSIS Multi-Criteria Ranker",
)


class AnalyzeRequest(BaseModel):
    reviews: List[str]
    criteria_seeds: Dict[str, List[str]]
    decision_matrix: List[List[float]]
    benefit_mask: List[bool]
    expert_weights: List[float]
    alternatives: Optional[List[str]] = None
    embedding_backend: str = Field(default="word2vec", pattern="^(word2vec|sbert)$")
    use_sentiment: bool = True


class MetricsRequest(BaseModel):
    target_scores: List[float]
    baseline_scores: List[float]


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "embedding_default": os.getenv("EMBEDDING_MODEL", "word2vec"),
        "textrank_damping": float(os.getenv("TEXTRANK_DAMPING", "0.85")),
    }


@app.post("/analyze")
def analyze_reviews(req: AnalyzeRequest):
    damping = float(os.getenv("TEXTRANK_DAMPING", "0.85"))
    tokenized_docs = preprocess_reviews(req.reviews)
    lda_topics = extract_lda_topics(tokenized_docs, num_topics=len(req.criteria_seeds))
    factor_weights = compute_textrank_weights(tokenized_docs, damping=damping)

    review_weights_dict = compute_criterion_weights(
        tokenized_docs=tokenized_docs,
        criteria_seeds=req.criteria_seeds,
        factor_weights=factor_weights,
        embedding_backend=req.embedding_backend,
        use_sentiment=req.use_sentiment,
    )
    criteria_order = list(req.criteria_seeds.keys())
    review_weights = [review_weights_dict[c] for c in criteria_order]

    exp_scores, exp_ranks = topsis_rank(req.decision_matrix, req.expert_weights, req.benefit_mask)
    rev_scores, rev_ranks = topsis_rank(req.decision_matrix, review_weights, req.benefit_mask)
    metrics = evaluate_discrimination(rev_scores, exp_scores)

    return {
        "filtered_review_count": len(tokenized_docs),
        "lda_topics": lda_topics,
        "top_textrank_factors": dict(list(factor_weights.items())[:10]),
        "criterion_weights": review_weights_dict,
        "expert_topsis": {"scores": exp_scores.tolist(), "ranks": exp_ranks.tolist()},
        "review_topsis": {"scores": rev_scores.tolist(), "ranks": rev_ranks.tolist()},
        "validation_metrics": metrics,
    }


@app.post("/compare-baselines")
def compare_baselines(req: AnalyzeRequest):
    damping = float(os.getenv("TEXTRANK_DAMPING", "0.85"))
    tokenized_docs = preprocess_reviews(req.reviews)
    criteria_order = list(req.criteria_seeds.keys())

    # Baseline 1: Expert SWARA
    b1_scores, b1_ranks = topsis_rank(req.decision_matrix, req.expert_weights, req.benefit_mask)
    b1_metrics = evaluate_discrimination(b1_scores, b1_scores)

    # Baseline 2: TF-IDF + Word2Vec
    tfidf_factors = compute_tfidf_weights(tokenized_docs)
    b2_w_dict = compute_criterion_weights(tokenized_docs, req.criteria_seeds, tfidf_factors, "word2vec", False)
    b2_scores, b2_ranks = topsis_rank(req.decision_matrix, [b2_w_dict[c] for c in criteria_order], req.benefit_mask)
    b2_metrics = evaluate_discrimination(b2_scores, b1_scores)

    # Baseline 3: TextRank + Word2Vec (Paper Core)
    tr_factors = compute_textrank_weights(tokenized_docs, damping=damping)
    b3_w_dict = compute_criterion_weights(tokenized_docs, req.criteria_seeds, tr_factors, "word2vec", False)
    b3_scores, b3_ranks = topsis_rank(req.decision_matrix, [b3_w_dict[c] for c in criteria_order], req.benefit_mask)
    b3_metrics = evaluate_discrimination(b3_scores, b1_scores)

    # Proposed: TextRank + Sentiment + Word2Vec/SBERT
    p_w_dict = compute_criterion_weights(
        tokenized_docs, req.criteria_seeds, tr_factors, req.embedding_backend, True
    )
    p_scores, p_ranks = topsis_rank(req.decision_matrix, [p_w_dict[c] for c in criteria_order], req.benefit_mask)
    p_metrics = evaluate_discrimination(p_scores, b1_scores)

    return {
        "baselines": {
            "Expert_SWARA": {"weights": dict(zip(criteria_order, req.expert_weights)), "scores": b1_scores.tolist(), "ranks": b1_ranks.tolist(), "metrics": b1_metrics},
            "TFIDF_Word2Vec": {"weights": b2_w_dict, "scores": b2_scores.tolist(), "ranks": b2_ranks.tolist(), "metrics": b2_metrics},
            "TextRank_Word2Vec": {"weights": b3_w_dict, "scores": b3_scores.tolist(), "ranks": b3_ranks.tolist(), "metrics": b3_metrics},
            f"Proposed_Sentiment_{req.embedding_backend.upper()}": {"weights": p_w_dict, "scores": p_scores.tolist(), "ranks": p_ranks.tolist(), "metrics": p_metrics},
        }
    }


@app.post("/evaluate/metrics")
def evaluate_metrics(req: MetricsRequest):
    return evaluate_discrimination(
        np.array(req.target_scores, dtype=float),
        np.array(req.baseline_scores, dtype=float),
    )