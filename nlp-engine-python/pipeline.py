import os
import re
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
from gensim import corpora, models
from gensim.models import Word2Vec
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STOPWORDS = {
    "the", "is", "and", "to", "for", "a", "an", "of", "in", "on", "it", "was",
    "by", "with", "that", "this", "are", "be", "as", "at", "but", "not", "very",
    "when", "after", "otherwise", "seems", "quite", "two", "days", "month",
}

NEGATIVE_LEXICON = {
    "delayed", "slow", "loose", "loud", "annoying", "high", "average",
    "terrible", "noisy", "bad", "poor", "broken", "worst", "issue", "problem",
}

POSITIVE_LEXICON = {
    "fast", "fresh", "quiet", "great", "efficient", "sleek", "top", "amazing",
    "spacious", "smooth", "premium", "sturdy", "good", "best", "affordable", "easy",
}

_SBERT_MODEL = None


def get_sbert_model():
    global _SBERT_MODEL
    if _SBERT_MODEL is None:
        from sentence_transformers import SentenceTransformer
        model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        if model_name == "word2vec":
            model_name = "all-MiniLM-L6-v2"
        _SBERT_MODEL = SentenceTransformer(model_name)
    return _SBERT_MODEL


def preprocess_reviews(reviews: List[str], min_chars: int = 5) -> List[List[str]]:
    """Filter invalid/short reviews and tokenize into clean lowercase terms."""
    tokenized_docs: List[List[str]] = []
    for text in reviews:
        if not text or len(text.strip()) < min_chars:
            continue
        tokens = re.findall(r"[a-zA-Z]{2,}", text.lower())
        cleaned = [t for t in tokens if t not in STOPWORDS]
        # Filter single-word repetitions
        if len(set(cleaned)) >= 2:
            tokenized_docs.append(cleaned)
    return tokenized_docs


def extract_lda_topics(
    tokenized_docs: List[List[str]], num_topics: int = 4, top_n: int = 6
) -> Dict[str, List[str]]:
    """Run Gensim LDA to discover latent consumer evaluation topics."""
    if not tokenized_docs:
        return {}
    dictionary = corpora.Dictionary(tokenized_docs)
    corpus = [dictionary.doc2bow(doc) for doc in tokenized_docs]
    lda = models.LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=min(num_topics, max(1, len(dictionary))),
        passes=10,
        random_state=42,
    )
    topics = {}
    for idx in range(lda.num_topics):
        terms = [word for word, _ in lda.show_topic(idx, topn=top_n)]
        topics[f"Topic_{idx + 1}"] = terms
    return topics


def compute_textrank_weights(
    tokenized_docs: List[List[str]],
    window_size: int = 3,
    damping: float = 0.85,
    top_k: int = 30,
) -> Dict[str, float]:
    """Build co-occurrence graph and compute PageRank/TextRank factor weights (Eq. 11)."""
    graph = nx.Graph()
    for doc in tokenized_docs:
        for i, word in enumerate(doc):
            for j in range(i + 1, min(i + window_size, len(doc))):
                neighbor = doc[j]
                if word == neighbor:
                    continue
                if graph.has_edge(word, neighbor):
                    graph[word][neighbor]["weight"] += 1.0
                else:
                    graph.add_edge(word, neighbor, weight=1.0)

    if graph.number_of_nodes() == 0:
        return {}

    scores = nx.pagerank(graph, alpha=damping, weight="weight")
    top_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    total = sum(v for _, v in top_items) or 1.0
    return {k: v / total for k, v in top_items}


def compute_tfidf_weights(tokenized_docs: List[List[str]], top_k: int = 30) -> Dict[str, float]:
    """Baseline TF-IDF term weighting for ablation comparison."""
    joined = [" ".join(doc) for doc in tokenized_docs]
    if not joined:
        return {}
    vec = TfidfVectorizer()
    mat = vec.fit_transform(joined)
    mean_scores = np.asarray(mat.mean(axis=0)).ravel()
    vocab = vec.get_feature_names_out()
    pairs = sorted(zip(vocab, mean_scores), key=lambda x: x[1], reverse=True)[:top_k]
    total = sum(v for _, v in pairs) or 1.0
    return {k: float(v / total) for k, v in pairs}


def compute_sentiment_multipliers(tokenized_docs: List[List[str]]) -> Dict[str, float]:
    """
    Aspect-level sentiment polarity multiplier alpha_t.
    Amplifies criteria associated with consumer complaints (negative polarity).
    """
    neg_counts: Dict[str, int] = {}
    total_counts: Dict[str, int] = {}

    for doc in tokenized_docs:
        neg_hits = sum(1 for t in doc if t in NEGATIVE_LEXICON)
        pos_hits = sum(1 for t in doc if t in POSITIVE_LEXICON)
        is_complaint = neg_hits > pos_hits
        for token in set(doc):
            total_counts[token] = total_counts.get(token, 0) + 1
            if is_complaint:
                neg_counts[token] = neg_counts.get(token, 0) + 1

    multipliers: Dict[str, float] = {}
    for token, total in total_counts.items():
        neg_ratio = neg_counts.get(token, 0) / total
        # Boost weight up to 1.5x for complaint-heavy terms
        multipliers[token] = 1.0 + 0.5 * neg_ratio
    return multipliers


def compute_criterion_weights(
    tokenized_docs: List[List[str]],
    criteria_seeds: Dict[str, List[str]],
    factor_weights: Dict[str, float],
    embedding_backend: str = "word2vec",
    use_sentiment: bool = False,
) -> Dict[str, float]:
    """
    Map factor weights to criteria via Word2Vec or SBERT cosine similarity (Eq. 12).
    """
    if not factor_weights or not criteria_seeds:
        n = max(1, len(criteria_seeds))
        return {c: 1.0 / n for c in criteria_seeds}

    sentiment_mult = compute_sentiment_multipliers(tokenized_docs) if use_sentiment else {}
    raw_weights = {c: 0.0 for c in criteria_seeds}

    if embedding_backend == "sbert":
        model = get_sbert_model()
        factors = list(factor_weights.keys())
        factor_embs = model.encode(factors, normalize_embeddings=True)

        criteria_names = list(criteria_seeds.keys())
        criteria_texts = [" ".join([c] + seeds) for c, seeds in criteria_seeds.items()]
        criteria_embs = model.encode(criteria_texts, normalize_embeddings=True)

        sim_matrix = cosine_similarity(factor_embs, criteria_embs)
        for i, term in enumerate(factors):
            alpha = sentiment_mult.get(term, 1.0)
            w_t = factor_weights[term] * alpha
            for j, crit in enumerate(criteria_names):
                sim = max(0.0, float(sim_matrix[i, j]))
                raw_weights[crit] += w_t * sim
    else:
        w2v = Word2Vec(
            sentences=tokenized_docs,
            vector_size=200,
            window=5,
            min_count=1,
            workers=2,
            epochs=30,
            seed=42,
        )
        for term, w_t in factor_weights.items():
            if term not in w2v.wv:
                continue
            alpha = sentiment_mult.get(term, 1.0)
            term_vec = w2v.wv[term].reshape(1, -1)
            for crit, seeds in criteria_seeds.items():
                valid_seeds = [s for s in seeds if s in w2v.wv]
                if not valid_seeds:
                    continue
                seed_vecs = np.mean([w2v.wv[s] for s in valid_seeds], axis=0).reshape(1, -1)
                sim = max(0.0, float(cosine_similarity(term_vec, seed_vecs)[0, 0]))
                raw_weights[crit] += (w_t * alpha) * sim

    total = sum(raw_weights.values())
    if total <= 0:
        n = len(criteria_seeds)
        return {c: 1.0 / n for c in criteria_seeds}
    return {c: float(v / total) for c, v in raw_weights.items()}


def topsis_rank(
    decision_matrix: List[List[float]],
    weights: List[float],
    benefit_mask: List[bool],
) -> Tuple[np.ndarray, np.ndarray]:
    """Euclidean TOPSIS multi-criteria ranking (Eqs. 6-10)."""
    X = np.array(decision_matrix, dtype=float)
    w = np.array(weights, dtype=float)
    w = w / (w.sum() or 1.0)

    # Vector normalization
    norms = np.linalg.norm(X, axis=0)
    norms[norms == 0] = 1.0
    R = X / norms
    V = R * w

    # Positive Ideal Solution (PIS) & Negative Ideal Solution (NIS)
    pis = np.array([V[:, j].max() if benefit_mask[j] else V[:, j].min() for j in range(V.shape[1])])
    nis = np.array([V[:, j].min() if benefit_mask[j] else V[:, j].max() for j in range(V.shape[1])])

    d_plus = np.linalg.norm(V - pis, axis=1)
    d_minus = np.linalg.norm(V - nis, axis=1)

    denom = d_plus + d_minus
    denom[denom == 0] = 1.0
    closeness = d_minus / denom

    # Rank 1 = highest closeness
    order = np.argsort(-closeness)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(closeness) + 1)
    return closeness, ranks


def evaluate_discrimination(
    target_scores: np.ndarray, baseline_scores: np.ndarray
) -> Dict[str, float]:
    """Compute Mean Deviation D_bar (Eq. 13) and Spearman rank correlation rho."""
    max_score = float(np.max(target_scores)) if len(target_scores) > 0 else 1.0
    if max_score == 0:
        max_score = 1.0
    deviations = (max_score - target_scores) / max_score
    mean_dev = float(np.mean(deviations))

    rho, _ = spearmanr(target_scores, baseline_scores)
    rho_val = 0.0 if np.isnan(rho) else float(rho)
    return {"mean_deviation": mean_dev, "spearman_rho": rho_val}