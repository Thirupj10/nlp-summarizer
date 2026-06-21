"""
Political News Multi-Document Summarizer
=========================================
Academic NLP Project — Domain-Specific Extractive Summarization
Stack: Python + sklearn + regex (no external NLTK/spaCy downloads needed)

Pipeline:
  1. Preprocessing       — sentence split (case-preserved), clean, stopword removal
  2. TF-IDF scoring       — vectorize sentences across all documents
  3. TextRank-style       — cosine similarity graph + PageRank scoring
  4. Political boosting   — domain-keyword density re-ranks sentences
  5. Entity detection     — rule-based NER for politicians/institutions/parties
  6. Topic classification — keyword-based tagging (Elections, Policy, etc.)
  7. Summary output       — top-K sentences in original order
  8. ROUGE eval           — ROUGE-1/2/L against reference summaries
"""

import re
import numpy as np
from collections import Counter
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


def split_sentences_raw(text: str) -> list[str]:
    """
    Split into sentences WITHOUT lowercasing — original case is preserved
    so that capitalization-based entity detection works downstream.
    """
    text = re.sub(r'\s+', ' ', text.strip())
    raw = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in raw if len(s.split()) > 4]


def remove_stopwords(sentence: str) -> str:
    """Remove stopwords for TF-IDF input."""
    tokens = sentence.lower().split()
    return ' '.join(t for t in tokens if t not in STOPWORDS)


def preprocess_documents(docs: list[str]) -> tuple[list[str], list[str]]:
    """
    Returns:
      all_sentences   — original-case sentences (for display + NER)
      cleaned_sents   — lowercased, stopword-removed sentences (for TF-IDF)
    """
    all_sentences = []
    for doc in docs:
        sents = split_sentences_raw(doc)
        all_sentences.extend(sents)

    cleaned_sents = [remove_stopwords(preprocess_text(s)) for s in all_sentences]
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
    row_sums = sim_matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    sim_matrix = sim_matrix / row_sums

    scores = np.ones(n) / n
    for _ in range(iterations):
        scores = (1 - damping) / n + damping * sim_matrix.T.dot(scores)

    return scores


# ─────────────────────────────────────────────
# 4. POLITICAL DOMAIN LEXICON & KEYWORD BOOSTING
# ─────────────────────────────────────────────

# Weighted political/governance vocabulary. Higher weight = stronger signal
# that a sentence is centrally about political substance (not just context).
POLITICAL_KEYWORDS = {
    "election": 3, "elections": 3, "vote": 2, "votes": 2, "voting": 2,
    "campaign": 2, "candidate": 2, "ballot": 2, "constituency": 2,
    "referendum": 3, "electorate": 2, "poll": 2, "polls": 2,
    "parliament": 3, "legislation": 3, "legislature": 3, "bill": 2,
    "amendment": 2, "policy": 2, "policies": 2, "government": 2,
    "governance": 2, "minister": 2, "ministry": 2, "president": 2,
    "prime minister": 3, "cabinet": 2, "coalition": 2, "opposition": 2,
    "ruling party": 3, "lawmakers": 2, "senate": 3, "congress": 2,
    "judiciary": 3, "supreme court": 4, "constitution": 3, "constitutional": 3,
    "ruling": 2, "verdict": 2, "tribunal": 2,
    "diplomacy": 3, "diplomatic": 2, "treaty": 3, "sanctions": 3,
    "foreign policy": 4, "geopolitics": 2, "summit": 2, "bilateral": 2,
    "negotiations": 2, "alliance": 2, "embassy": 2,
    "budget": 2, "tariff": 2, "tariffs": 2, "fiscal": 2, "subsidy": 2,
    "taxation": 2, "economic policy": 3,
}


def political_boost_scores(sentences: list[str]) -> np.ndarray:
    """
    Computes a normalized (0-1) political-relevance score per sentence
    based on weighted domain-keyword density.
    """
    raw_scores = []
    for s in sentences:
        s_low = s.lower()
        score = 0
        for kw, weight in POLITICAL_KEYWORDS.items():
            if kw in s_low:
                score += weight
        raw_scores.append(score)

    arr = np.array(raw_scores, dtype=float)
    if arr.max() > 0:
        arr = arr / arr.max()
    return arr


# ─────────────────────────────────────────────
# 5. RULE-BASED NAMED ENTITY DETECTION
# ─────────────────────────────────────────────
# Lightweight, dependency-free NER using capitalization heuristics.
# Detects likely politicians, parties, and institutions (e.g. "Supreme Court",
# "Election Commission", "Prime Minister's Office"). This is a deliberate
# design choice to keep the pipeline free of heavy ML/NER libraries —
# documented as a limitation in the project report.

_TITLE_PATTERN = re.compile(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b')
_SENTENCE_INITIAL_SKIP = {
    "The", "A", "An", "This", "That", "These", "Those", "It", "In", "On",
    "At", "For", "With", "And", "But", "Or", "As", "After", "Before",
    "During", "Following", "Despite", "While", "Since",
}


def extract_entities(sentences: list[str], top_n: int = 15) -> list[tuple[str, int]]:
    """
    Returns the most frequent capitalized multi/single-word entities.
    Leading determiner/conjunction words that get swept into a regex match
    (e.g. "The Election Commission") are stripped so the entity reads cleanly
    (e.g. "Election Commission").
    """
    counts: Counter = Counter()
    for sent in sentences:
        sent = sent.strip()
        for m in _TITLE_PATTERN.finditer(sent):
            words = m.group(1).split()
            while words and words[0] in _SENTENCE_INITIAL_SKIP:
                words.pop(0)
            if not words:
                continue
            phrase = ' '.join(words)
            if len(phrase) < 3:
                continue
            counts[phrase] += 1
    return counts.most_common(top_n)


# ─────────────────────────────────────────────
# 6. TOPIC CLASSIFICATION (rule-based, keyword density)
# ─────────────────────────────────────────────

TOPIC_KEYWORDS = {
    "Elections & Campaigns": [
        "election", "vote", "campaign", "ballot", "constituency",
        "referendum", "candidate", "poll", "electorate",
    ],
    "Policy & Governance": [
        "policy", "legislation", "bill", "amendment", "government",
        "governance", "parliament", "law", "reform", "regulation",
    ],
    "International Relations": [
        "diplomacy", "treaty", "summit", "bilateral", "sanctions",
        "foreign policy", "geopolitics", "alliance", "diplomatic", "embassy",
    ],
    "Judiciary & Law": [
        "court", "judiciary", "constitution", "ruling", "verdict",
        "justice", "tribunal", "litigation",
    ],
    "Economy & Politics": [
        "budget", "tariff", "fiscal", "subsidy", "taxation",
        "economic policy", "trade policy",
    ],
}


def classify_topics(sentences: list[str]) -> dict:
    """Returns percentage distribution of sentences across political topics."""
    text = ' '.join(sentences).lower()
    scores = {}
    for topic, kws in TOPIC_KEYWORDS.items():
        scores[topic] = sum(text.count(kw) for kw in kws)

    total = sum(scores.values())
    if total == 0:
        return {topic: 0.0 for topic in TOPIC_KEYWORDS}
    return {topic: round(v / total * 100, 1) for topic, v in scores.items()}


# ─────────────────────────────────────────────
# 7. SUMMARY GENERATION
# ─────────────────────────────────────────────

def generate_summary(
    docs: list[str],
    top_k: int = 5,
    use_political_boost: bool = True,
    boost_weight: float = 0.3,
) -> dict:
    """
    Full pipeline: preprocess -> TF-IDF -> TextRank -> political boost
    -> top-K summary -> entities -> topic distribution.

    Returns a dict with:
      summary        — final summary string
      ranked         — list of (score, sentence) sorted by score
      all_sentences  — all extracted sentences (original case)
      entities       — list of (entity, frequency) tuples
      topics         — dict of topic -> percentage
      scores         — final combined relevance scores
    """
    empty = {
        "summary": "", "ranked": [], "all_sentences": [],
        "entities": [], "topics": {}, "scores": [],
    }
    if not docs:
        return empty

    all_sentences, cleaned_sents = preprocess_documents(docs)
    if len(all_sentences) == 0:
        return {**empty, "summary": "No extractable sentences found."}

    top_k = min(top_k, len(all_sentences))

    tfidf_matrix, _ = build_tfidf_matrix(cleaned_sents)
    textrank = textrank_scores(tfidf_matrix)

    # Normalize TextRank scores to 0-1 before combining with the boost
    if textrank.max() > 0:
        textrank_norm = textrank / textrank.max()
    else:
        textrank_norm = textrank

    if use_political_boost:
        boost = political_boost_scores(all_sentences)
        final_scores = (1 - boost_weight) * textrank_norm + boost_weight * boost
    else:
        final_scores = textrank_norm

    ranked_indices = np.argsort(final_scores)[::-1]
    top_indices = sorted(ranked_indices[:top_k])

    summary_sentences = [all_sentences[i] for i in top_indices]
    summary = ' '.join(summary_sentences)

    ranked = [(float(final_scores[i]), all_sentences[i]) for i in ranked_indices]
    entities = extract_entities(all_sentences)
    topics = classify_topics(all_sentences)

    return {
        "summary": summary,
        "ranked": ranked,
        "all_sentences": all_sentences,
        "entities": entities,
        "topics": topics,
        "scores": final_scores.tolist(),
    }


# ─────────────────────────────────────────────
# 8. ROUGE EVALUATION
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
# CLI DEMO — Political news sample documents
# ─────────────────────────────────────────────
# Original, neutral, civics-style descriptive text (no real named
# politicians, no real-article reproduction) — written for demonstration
# and to avoid copyright/real-person concerns.

SAMPLE_DOCS = [
    """
    The national Election Commission confirmed today that the general election will be held
    in five phases over the coming month, with more than nine hundred million citizens eligible
    to vote. The ruling coalition and the main opposition alliance have both launched their
    campaigns, focusing heavily on economic policy and employment. Election officials said
    additional security personnel would be deployed in sensitive constituencies to ensure a
    free and fair voting process. The Election Commission also announced new measures to
    speed up vote counting and reduce delays in announcing results.
    """,
    """
    Parliament passed a major piece of legislation this week after weeks of debate between the
    ruling party and the opposition. The bill, which amends existing labor regulations, was
    approved by a majority vote in the lower house and now moves to the upper house for final
    review. The Prime Minister's office welcomed the passage of the bill, calling it a step
    toward modernizing governance. Opposition lawmakers criticized parts of the legislation,
    arguing that the reforms were rushed through without sufficient public consultation.
    """,
    """
    Foreign ministers from several countries met at a regional summit to discuss new trade
    treaties and diplomatic cooperation. The talks focused on reducing tariffs and strengthening
    bilateral relations amid rising global tensions. Diplomats described the negotiations as
    constructive, though disagreements remained over sanctions policy. A joint statement issued
    after the summit emphasized the importance of dialogue and multilateral diplomacy in
    resolving ongoing disputes between neighboring nations.
    """,
    """
    The Supreme Court issued a landmark ruling today on a constitutional challenge to a recent
    amendment passed by the legislature. In a majority verdict, the judiciary held that the
    amendment did not violate fundamental rights, though two judges dissented. Legal experts
    said the ruling could have significant implications for future legislation. The judgment
    was welcomed by the government, while opposition leaders said they would continue to
    challenge the law through further appeals to the tribunal.
    """,
    """
    The finance ministry presented its annual budget to parliament, outlining new fiscal policy
    measures including changes to taxation and subsidy programs. The budget proposes higher
    spending on infrastructure while introducing tariffs on select imports to protect domestic
    industries. Economists noted that the economic policy reflects an attempt to balance growth
    with fiscal discipline. Opposition members criticized the budget, arguing it does not do
    enough to address inflation and unemployment.
    """,
]

REFERENCE = """
The Election Commission announced a multi-phase general election with strict security measures.
Parliament passed new labor legislation despite opposition criticism over insufficient consultation.
A regional summit addressed trade treaties and diplomatic cooperation amid sanctions disagreements.
The Supreme Court upheld a constitutional amendment in a majority ruling, with two dissenting judges.
The government's new budget introduced fiscal policy changes including tariffs and taxation reforms.
"""

if __name__ == "__main__":
    print("=" * 60)
    print("  Political News Multi-Document Summarizer")
    print("=" * 60)

    result = generate_summary(SAMPLE_DOCS, top_k=5, use_political_boost=True, boost_weight=0.3)

    print(f"\n📄 Input: {len(SAMPLE_DOCS)} documents")
    print(f"   Total sentences extracted: {len(result['all_sentences'])}\n")

    print("─" * 60)
    print("📝 GENERATED SUMMARY:")
    print("─" * 60)
    print(result["summary"])

    print("\n" + "─" * 60)
    print("🏷️  TOPIC DISTRIBUTION:")
    print("─" * 60)
    for topic, pct in result["topics"].items():
        print(f"  {topic:28s} {pct:5.1f}%")

    print("\n" + "─" * 60)
    print("🧑‍⚖️  TOP DETECTED ENTITIES:")
    print("─" * 60)
    for ent, freq in result["entities"][:10]:
        print(f"  {ent:30s} ×{freq}")

    print("\n" + "─" * 60)
    print("🏆 TOP RANKED SENTENCES:")
    print("─" * 60)
    for i, (score, sent) in enumerate(result["ranked"][:6], 1):
        print(f"  {i}. [{score:.4f}] {sent[:90]}...")

    print("\n" + "─" * 60)
    print("📊 ROUGE EVALUATION:")
    print("─" * 60)
    scores = evaluate(result["summary"], REFERENCE)
    for metric, vals in scores.items():
        print(f"  {metric}: P={vals['precision']:.4f}  R={vals['recall']:.4f}  F1={vals['f1']:.4f}")

    print("\n✅ Done.")
