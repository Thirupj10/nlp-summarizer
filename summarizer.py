"""
Multi-Document Extractive Summarizer
=====================================
Academic NLP Project — Generative AI / Summarization
Stack: Python + sklearn + regex (no external NLTK downloads needed)

Pipeline:
  1. Preprocessing  — sentence split, clean, stopword removal
  2. TF-IDF scoring — vectorize sentences across all documents
  3. TextRank-style  — cosine similarity graph + PageRank scoring
  4. Summary output  — top-K sentences in original order
  5. ROUGE eval      — ROUGE-1/2/L against reference summaries
"""

import re
import math
import numpy as np
from collections import defaultdict, Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────
# 1. PREPROCESSING
# ─────────────────────────────────────────────

STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because
been before being below between both but by can't cannot could couldn't did didn't
do does doesn't doing don't down during each few for from further get got had
hadn't has hasn't have haven't having he he'd he'll he's her here here's hers
herself him himself his how how's i i'd i'll i'm i've if in into is isn't it
it's its itself let's me more most mustn't my myself no nor not of off on once
only or other ought our ours ourselves out over own same shan't she she'd she'll
she's should shouldn't so some such than that that's the their theirs them
themselves then there there's these they they'd they'll they're they've this
those through to too under until up very was wasn't we we'd we'll we're we've
were weren't what what's when when's where where's which while who who's whom
why why's will with won't would wouldn't you you'd you'll you're you've your
yours yourself yourselves
""".split())


def preprocess_text(text: str) -> str:
    """Lowercase, remove special chars, keep sentence-ending punctuation."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s.!?]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def split_sentences(text: str) -> list[str]:
    """Split text into sentences using regex."""
    raw = re.split(r'(?<=[.!?])\s+', text.strip())
    # Filter very short fragments
    return [s.strip() for s in raw if len(s.split()) > 4]


def remove_stopwords(sentence: str) -> str:
    """Remove stopwords for TF-IDF input."""
    tokens = sentence.lower().split()
    return ' '.join(t for t in tokens if t not in STOPWORDS)


def preprocess_documents(docs: list[str]) -> tuple[list[str], list[str]]:
    """
    Returns:
      all_sentences   — original sentences (for output)
      cleaned_sents   — stopword-removed sentences (for TF-IDF)
    """
    all_sentences = []
    for doc in docs:
        cleaned_doc = preprocess_text(doc)
        sents = split_sentences(cleaned_doc)
        all_sentences.extend(sents)

    cleaned_sents = [remove_stopwords(s) for s in all_sentences]
    return all_sentences, cleaned_sents


# ─────────────────────────────────────────────
# 2. TF-IDF VECTORIZATION
# ─────────────────────────────────────────────

def build_tfidf_matrix(cleaned_sents: list[str]):
    """Vectorize sentences using TF-IDF."""
    vectorizer = TfidfVectorizer(min_df=1, max_df=0.95)
    tfidf_matrix = vectorizer.fit_transform(cleaned_sents)
    return tfidf_matrix, vectorizer


# ─────────────────────────────────────────────
# 3. TEXTRANK-STYLE SCORING (cosine similarity graph)
# ─────────────────────────────────────────────

def textrank_scores(tfidf_matrix, damping=0.85, iterations=50) -> np.ndarray:
    """
    Build a cosine similarity graph between sentences,
    then run PageRank-style iterative scoring.
    """
    sim_matrix = cosine_similarity(tfidf_matrix)
    np.fill_diagonal(sim_matrix, 0)  # remove self-loops

    n = sim_matrix.shape[0]
    # Normalize rows
    row_sums = sim_matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1   # avoid division by zero
    sim_matrix = sim_matrix / row_sums

    # PageRank iteration
    scores = np.ones(n) / n
    for _ in range(iterations):
        scores = (1 - damping) / n + damping * sim_matrix.T.dot(scores)

    return scores


# ─────────────────────────────────────────────
# 4. SUMMARY GENERATION
# ─────────────────────────────────────────────

def generate_summary(docs: list[str], top_k: int = 5) -> dict:
    """
    Full pipeline: preprocess → TF-IDF → TextRank → top-K summary.

    Returns a dict with:
      summary       — final summary string
      ranked        — list of (score, sentence) sorted by score
      all_sentences — all extracted sentences
    """
    if not docs:
        return {"summary": "", "ranked": [], "all_sentences": []}

    all_sentences, cleaned_sents = preprocess_documents(docs)

    if len(all_sentences) == 0:
        return {"summary": "No extractable sentences found.", "ranked": [], "all_sentences": []}

    top_k = min(top_k, len(all_sentences))

    tfidf_matrix, _ = build_tfidf_matrix(cleaned_sents)
    scores = textrank_scores(tfidf_matrix)

    # Rank sentences
    ranked_indices = np.argsort(scores)[::-1]
    top_indices = sorted(ranked_indices[:top_k])  # restore original order

    summary_sentences = [all_sentences[i] for i in top_indices]
    summary = ' '.join(summary_sentences)

    ranked = [(float(scores[i]), all_sentences[i]) for i in ranked_indices]

    return {
        "summary": summary,
        "ranked": ranked,
        "all_sentences": all_sentences,
        "scores": scores.tolist(),
    }


# ─────────────────────────────────────────────
# 5. ROUGE EVALUATION
# ─────────────────────────────────────────────

def tokenize(text: str) -> list[str]:
    return re.findall(r'\b[a-z]+\b', text.lower())


def get_ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))


def rouge_n(hypothesis: str, reference: str, n: int) -> dict:
    hyp_tokens = tokenize(hypothesis)
    ref_tokens = tokenize(reference)

    hyp_ngrams = get_ngrams(hyp_tokens, n)
    ref_ngrams = get_ngrams(ref_tokens, n)

    overlap = sum((hyp_ngrams & ref_ngrams).values())
    precision = overlap / max(sum(hyp_ngrams.values()), 1)
    recall    = overlap / max(sum(ref_ngrams.values()), 1)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def lcs_length(x: list, y: list) -> int:
    """Compute LCS length (space-optimised DP)."""
    m, n = len(x), len(y)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            curr[j] = prev[j-1] + 1 if x[i-1] == y[j-1] else max(curr[j-1], prev[j])
        prev = curr
    return prev[n]


def rouge_l(hypothesis: str, reference: str) -> dict:
    hyp_tokens = tokenize(hypothesis)
    ref_tokens = tokenize(reference)
    lcs = lcs_length(hyp_tokens, ref_tokens)
    precision = lcs / max(len(hyp_tokens), 1)
    recall    = lcs / max(len(ref_tokens), 1)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def evaluate(hypothesis: str, reference: str) -> dict:
    return {
        "ROUGE-1": rouge_n(hypothesis, reference, 1),
        "ROUGE-2": rouge_n(hypothesis, reference, 2),
        "ROUGE-L": rouge_l(hypothesis, reference),
    }


# ─────────────────────────────────────────────
# CLI DEMO
# ─────────────────────────────────────────────

SAMPLE_DOCS = [
    """
    Natural language processing (NLP) is a subfield of linguistics, computer science, and artificial
    intelligence concerned with the interactions between computers and human language. It involves
    programming computers to process and analyze large amounts of natural language data. The goal is
    a computer capable of understanding the contents of documents, including the contextual nuances
    of the language within them. NLP combines rule-based modeling of human language with statistical,
    machine learning, and deep learning models.
    """,
    """
    Transformer models have revolutionized the field of NLP since the introduction of the attention
    mechanism. BERT and GPT are two prominent examples of transformer-based architectures. BERT uses
    bidirectional training of transformers for language modeling, achieving state-of-the-art results
    on many benchmarks. GPT models use autoregressive language modeling and have scaled to billions
    of parameters. These models are pre-trained on large corpora and fine-tuned for downstream tasks
    such as classification, summarization, translation, and question answering.
    """,
    """
    Text summarization is the process of creating a short, accurate, and fluent summary of a longer
    document. Extractive summarization selects existing sentences from the source document to form
    the summary. Abstractive summarization generates new sentences that may not appear in the original
    text. Evaluation metrics such as ROUGE measure the overlap between the generated summary and a
    reference summary. Summarization has applications in news aggregation, scientific literature
    review, legal document processing, and customer feedback analysis.
    """
]

REFERENCE = """
NLP enables computers to process human language using machine learning and deep learning.
Transformer models like BERT and GPT have advanced NLP tasks including summarization.
Text summarization can be extractive or abstractive and is evaluated using ROUGE metrics.
"""

if __name__ == "__main__":
    print("=" * 60)
    print("  Multi-Document NLP Summarizer")
    print("=" * 60)

    result = generate_summary(SAMPLE_DOCS, top_k=4)

    print(f"\n📄 Input: {len(SAMPLE_DOCS)} documents")
    print(f"   Total sentences extracted: {len(result['all_sentences'])}\n")

    print("─" * 60)
    print("📝 GENERATED SUMMARY:")
    print("─" * 60)
    print(result["summary"])

    print("\n─" * 60)
    print("🏆 TOP RANKED SENTENCES:")
    print("─" * 60)
    for i, (score, sent) in enumerate(result["ranked"][:6], 1):
        print(f"  {i}. [{score:.4f}] {sent[:90]}...")

    print("\n─" * 60)
    print("📊 ROUGE EVALUATION:")
    print("─" * 60)
    scores = evaluate(result["summary"], REFERENCE)
    for metric, vals in scores.items():
        print(f"  {metric}: P={vals['precision']:.4f}  R={vals['recall']:.4f}  F1={vals['f1']:.4f}")

    print("\n✅ Done.")
