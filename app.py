"""
Streamlit UI — Political News Multi-Document Summarizer
Run: streamlit run app.py
"""

import streamlit as st
from summarizer import generate_summary, evaluate, SAMPLE_DOCS

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="Political News Summarizer",
    page_icon="🏛️",
    layout="wide",
)

st.title("🏛️ Political News Multi-Document Summarizer")
st.caption("Domain-specific extractive summarization — TF-IDF + TextRank + political keyword boosting | Academic NLP Project")

st.markdown("---")

# ── Sidebar controls ──────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    num_docs = st.slider("Number of input documents", 1, 5, 3)
    top_k    = st.slider("Summary sentences (top-K)", 2, 8, 5)
    show_ranked = st.checkbox("Show ranked sentences", value=True)

    st.markdown("---")
    st.subheader("🏛️ Political Tuning")
    use_boost = st.checkbox("Enable political keyword boosting", value=True)
    boost_weight = st.slider(
        "Boost weight", 0.0, 1.0, 0.3, 0.05,
        help="How much political-relevance scoring influences sentence ranking, "
             "relative to pure TextRank centrality."
    )

    st.markdown("---")
    st.markdown("**Pipeline:**")
    st.markdown("1. Sentence splitting (case-preserved) + stopword removal")
    st.markdown("2. TF-IDF vectorization (sklearn)")
    st.markdown("3. Cosine similarity graph (TextRank)")
    st.markdown("4. Political keyword boosting")
    st.markdown("5. Entity detection + topic classification")
    st.markdown("6. Top-K extraction + ROUGE eval")

# ── Document input ────────────────────────────────────────
st.subheader("📄 Input Documents")

load_sample = st.button("📰 Load Sample Political Documents")

docs = []
cols = st.columns(min(num_docs, 3))
for i in range(num_docs):
    col = cols[i % len(cols)]
    default_text = SAMPLE_DOCS[i].strip() if (load_sample and i < len(SAMPLE_DOCS)) else ""
    with col:
        text = st.text_area(
            f"Document {i+1}",
            value=default_text,
            height=180,
            placeholder=f"Paste political news article / speech excerpt {i+1} here...",
            key=f"doc_{i}_{load_sample}",
        )
        if text.strip():
            docs.append(text)

# Optional reference for ROUGE
st.subheader("📋 Reference Summary (optional — for ROUGE evaluation)")
reference = st.text_area(
    "Paste a human-written reference summary here",
    height=100,
    placeholder="Leave blank to skip ROUGE evaluation..."
)

st.markdown("---")

# ── Run button ────────────────────────────────────────────
if st.button("🚀 Generate Summary", type="primary"):
    if len(docs) == 0:
        st.error("Please enter at least one document.")
    else:
        with st.spinner("Processing..."):
            result = generate_summary(
                docs, top_k=top_k,
                use_political_boost=use_boost,
                boost_weight=boost_weight,
            )

        st.success(f"✅ Summarized {len(docs)} document(s) | {len(result['all_sentences'])} sentences extracted")

        # Summary output
        st.subheader("📝 Generated Summary")
        st.info(result["summary"])

        # Stats
        col1, col2, col3 = st.columns(3)
        col1.metric("Documents", len(docs))
        col2.metric("Total Sentences", len(result["all_sentences"]))
        col3.metric("Summary Sentences", top_k)

        st.markdown("---")

        # Topic classification + entities side by side
        tcol, ecol = st.columns(2)

        with tcol:
            st.subheader("🏷️ Topic Distribution")
            topics = result["topics"]
            if any(v > 0 for v in topics.values()):
                st.bar_chart(topics)
            else:
                st.caption("No political-topic keywords detected in this input.")

        with ecol:
            st.subheader("🧑‍⚖️ Detected Entities")
            entities = result["entities"]
            if entities:
                chip_text = "  ".join(f"`{ent}` ×{freq}" for ent, freq in entities[:12])
                st.markdown(chip_text)
            else:
                st.caption("No capitalized entities detected in this input.")

        st.markdown("---")

        # Ranked sentences
        if show_ranked:
            st.subheader("🏆 Top Ranked Sentences")
            for rank, (score, sent) in enumerate(result["ranked"][:8], 1):
                with st.expander(f"#{rank}  [{score:.4f}]  {sent[:70]}..."):
                    st.write(sent)

        # ROUGE scores
        if reference.strip():
            st.subheader("📊 ROUGE Evaluation")
            scores = evaluate(result["summary"], reference)
            r1, r2, rl = st.columns(3)
            r1.metric("ROUGE-1 F1", f"{scores['ROUGE-1']['f1']:.4f}",
                      help=f"P={scores['ROUGE-1']['precision']}  R={scores['ROUGE-1']['recall']}")
            r2.metric("ROUGE-2 F1", f"{scores['ROUGE-2']['f1']:.4f}",
                      help=f"P={scores['ROUGE-2']['precision']}  R={scores['ROUGE-2']['recall']}")
            rl.metric("ROUGE-L F1", f"{scores['ROUGE-L']['f1']:.4f}",
                      help=f"P={scores['ROUGE-L']['precision']}  R={scores['ROUGE-L']['recall']}")

        # Download
        st.download_button(
            "⬇️ Download Summary (.txt)",
            data=result["summary"],
            file_name="political_summary_output.txt",
            mime="text/plain"
        )
