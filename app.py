"""
Streamlit UI — Multi-Document NLP Summarizer
Run: streamlit run app.py
"""

import streamlit as st
from summarizer import generate_summary, evaluate

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="NLP Multi-Doc Summarizer",
    page_icon="📝",
    layout="wide",
)

st.title("📝 Multi-Document NLP Summarizer")
st.caption("Extractive summarization using TF-IDF + TextRank | Academic NLP Project")

st.markdown("---")

# ── Sidebar controls ──────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    num_docs = st.slider("Number of input documents", 1, 5, 3)
    top_k    = st.slider("Summary sentences (top-K)", 2, 8, 4)
    show_ranked = st.checkbox("Show ranked sentences", value=True)
    st.markdown("---")
    st.markdown("**Pipeline:**")
    st.markdown("1. Sentence splitting + stopword removal")
    st.markdown("2. TF-IDF vectorization (sklearn)")
    st.markdown("3. Cosine similarity graph (TextRank)")
    st.markdown("4. Top-K extraction + ROUGE eval")

# ── Document input ────────────────────────────────────────
st.subheader("📄 Input Documents")
docs = []
cols = st.columns(min(num_docs, 3))
for i in range(num_docs):
    col = cols[i % len(cols)]
    with col:
        text = st.text_area(
            f"Document {i+1}",
            height=180,
            placeholder=f"Paste document {i+1} content here...",
            key=f"doc_{i}"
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
            result = generate_summary(docs, top_k=top_k)

        st.success(f"✅ Summarized {len(docs)} document(s) | {len(result['all_sentences'])} sentences extracted")

        # Summary output
        st.subheader("📝 Generated Summary")
        st.info(result["summary"])

        # Stats
        col1, col2, col3 = st.columns(3)
        col1.metric("Documents", len(docs))
        col2.metric("Total Sentences", len(result["all_sentences"]))
        col3.metric("Summary Sentences", top_k)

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
            file_name="summary_output.txt",
            mime="text/plain"
        )
