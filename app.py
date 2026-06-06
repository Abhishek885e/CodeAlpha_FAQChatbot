import streamlit as st
import pandas as pd
import anthropic
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Assistant", page_icon="✦", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,600;1,9..40,300&family=Space+Mono:wght@400;700&display=swap');
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp {
    background-color: #0d0d0d;
    background-image: radial-gradient(ellipse 80% 50% at 20% -10%, rgba(99,102,241,0.15) 0%, transparent 60%), radial-gradient(ellipse 60% 40% at 80% 110%, rgba(16,185,129,0.10) 0%, transparent 55%);
    min-height: 100vh;
}
section[data-testid="stSidebar"] { background: #111111; border-right: 1px solid #1f1f1f; }
section[data-testid="stSidebar"] * { color: #e5e5e5 !important; }
.header-wrap { text-align: center; padding: 3rem 0 1.5rem; }
.badge { display: inline-block; font-family: 'Space Mono', monospace; font-size: 0.7rem; letter-spacing: 0.15em; color: #6ee7b7; background: rgba(110,231,183,0.08); border: 1px solid rgba(110,231,183,0.25); border-radius: 999px; padding: 4px 14px; margin-bottom: 1.2rem; text-transform: uppercase; }
.main-title { font-size: clamp(2.2rem, 5vw, 3.8rem); font-weight: 600; color: #f5f5f5; letter-spacing: -0.03em; line-height: 1.1; margin: 0 0 0.6rem; }
.main-title span { background: linear-gradient(135deg, #818cf8 0%, #34d399 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; }
.subtitle { color: #6b7280; font-size: 1.05rem; font-weight: 300; margin: 0; }
.chat-wrapper { max-width: 780px; margin: 0 auto; padding: 0 1rem 6rem; }
.msg-row { display: flex; gap: 12px; margin-bottom: 1.6rem; animation: fadeUp 0.3s ease both; }
@keyframes fadeUp { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:translateY(0); } }
.msg-row.user { flex-direction: row-reverse; }
.avatar { width: 34px; height: 34px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 0.85rem; flex-shrink: 0; margin-top: 4px; }
.avatar.bot { background: linear-gradient(135deg, #6366f1, #34d399); color: white; font-family: 'Space Mono', monospace; }
.avatar.user { background: #1f1f1f; border: 1px solid #2e2e2e; color: #9ca3af; }
.bubble { max-width: 78%; padding: 13px 17px; border-radius: 16px; font-size: 0.95rem; line-height: 1.6; }
.bubble.bot { background: #161616; border: 1px solid #222; color: #e5e5e5; border-top-left-radius: 4px; }
.bubble.user { background: linear-gradient(135deg, #4f46e5, #6366f1); color: white; border-top-right-radius: 4px; text-align: right; }
.bubble .meta { font-family: 'Space Mono', monospace; font-size: 0.65rem; color: #6ee7b7; letter-spacing: 0.05em; margin-bottom: 4px; text-transform: uppercase; }
.bubble.user .meta { color: rgba(255,255,255,0.55); }
.source-chip { display: inline-block; font-family: 'Space Mono', monospace; font-size: 0.6rem; letter-spacing: 0.08em; color: #6ee7b7; background: rgba(110,231,183,0.08); border: 1px solid rgba(110,231,183,0.2); border-radius: 999px; padding: 2px 9px; margin-top: 6px; }
.source-chip.ai { color: #a5b4fc; background: rgba(165,180,252,0.08); border-color: rgba(165,180,252,0.2); }
.empty-state { text-align: center; padding: 4rem 1rem; color: #374151; }
.empty-icon { font-size: 3rem; margin-bottom: 1rem; opacity: 0.3; }
.empty-text { font-size: 0.95rem; font-style: italic; }
.stTextInput input { background: #161616 !important; border: 1px solid #2a2a2a !important; border-radius: 12px !important; color: #f5f5f5 !important; font-family: 'DM Sans', sans-serif !important; font-size: 0.95rem !important; padding: 12px 16px !important; }
.stTextInput input:focus { border-color: #4f46e5 !important; box-shadow: 0 0 0 3px rgba(79,70,229,0.15) !important; }
.stButton > button { width: 100%; padding: 13px 0; border: none; border-radius: 12px; font-family: 'DM Sans', sans-serif; font-size: 0.95rem; font-weight: 600; color: white; background: linear-gradient(135deg, #4f46e5, #6366f1); cursor: pointer; transition: opacity 0.2s, transform 0.1s; }
.stButton > button:hover { opacity: 0.9; transform: translateY(-1px); }
.feature-pill { display: flex; align-items: center; gap: 8px; background: #1a1a1a; border: 1px solid #252525; border-radius: 10px; padding: 8px 12px; margin-bottom: 8px; font-size: 0.82rem; color: #d1d5db; }
.feature-pill .dot { width: 6px; height: 6px; border-radius: 50%; background: #34d399; flex-shrink: 0; }
hr { border-color: #1f1f1f !important; }
</style>
""", unsafe_allow_html=True)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

@st.cache_resource
def load_faq():
    df = pd.read_csv("faq.csv")
    vectorizer = TfidfVectorizer()
    q_vectors = vectorizer.fit_transform(df["question"])
    return df, vectorizer, q_vectors

faq_df, vectorizer, question_vectors = load_faq()

def find_faq_answer(user_question, threshold=0.45):
    user_vec = vectorizer.transform([user_question])
    scores = cosine_similarity(user_vec, question_vectors)
    best_idx = scores.argmax()
    best_score = float(scores[0][best_idx])
    if best_score >= threshold:
        return faq_df.iloc[best_idx]["answer"], best_score
    return None, best_score

def ask_claude(user_question, faq_context):
    client = anthropic.Anthropic()
    system_prompt = f"""You are a friendly and helpful customer support AI assistant.
You have access to a FAQ knowledge base:
{faq_context}
Guidelines:
- Answer questions clearly and concisely.
- If the question relates to the FAQ, use that info.
- For general questions outside the FAQ, answer helpfully from your knowledge.
- Keep responses brief (2-4 sentences unless detail is needed).
- Use a warm, professional tone.
- Never say you cannot help — always provide the best answer you can.
"""
    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=512,
        system=system_prompt,
        messages=[{"role": "user", "content": user_question}],
    )
    return message.content[0].text

with st.sidebar:
    st.markdown("### ✦ AI Assistant")
    st.markdown("---")
    st.markdown("**Capabilities**")
    for f in ["Matches FAQ knowledge base", "Claude AI for any question", "Persistent chat history", "Source transparency"]:
        st.markdown(f'<div class="feature-pill"><div class="dot"></div>{f}</div>', unsafe_allow_html=True)
    st.markdown("---")
    if st.button("🗑 Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()
    st.markdown("---")
    st.markdown('<p style="font-size:0.75rem;color:#4b5563;font-family:Space Mono,monospace;">CodeAlpha Internship Project</p>', unsafe_allow_html=True)

st.markdown("""
<div class="header-wrap">
    <div class="badge">✦ AI-Powered Support</div>
    <h1 class="main-title">Ask me <span>anything</span></h1>
    <p class="subtitle">FAQ knowledge base · Claude AI fallback · Instant answers</p>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([5, 1])
with col1:
    user_question = st.text_input("Q", placeholder="e.g. What is your return policy? or Explain quantum computing", label_visibility="collapsed")
with col2:
    send = st.button("Send →")

if send and user_question.strip():
    faq_answer, score = find_faq_answer(user_question)
    if faq_answer:
        answer = faq_answer
        source = "faq"
    else:
        faq_context = "\n".join(f"Q: {row['question']}\nA: {row['answer']}" for _, row in faq_df.iterrows())
        with st.spinner("Thinking…"):
            answer = ask_claude(user_question, faq_context)
        source = "ai"
    st.session_state.chat_history.append({"question": user_question, "answer": answer, "source": source})
    st.rerun()

st.markdown('<div class="chat-wrapper">', unsafe_allow_html=True)

if not st.session_state.chat_history:
    st.markdown('<div class="empty-state"><div class="empty-icon">✦</div><div class="empty-text">No messages yet. Ask anything above.</div></div>', unsafe_allow_html=True)
else:
    for chat in reversed(st.session_state.chat_history):
        source_label = "FAQ Match" if chat["source"] == "faq" else "Claude AI"
        source_class = "" if chat["source"] == "faq" else "ai"
        st.markdown(f'<div class="msg-row user"><div class="avatar user">You</div><div class="bubble user"><div class="meta">You</div>{chat["question"]}</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="msg-row"><div class="avatar bot">✦</div><div class="bubble bot"><div class="meta">Assistant</div>{chat["answer"]}<br><span class="source-chip {source_class}">{source_label}</span></div></div>', unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)

with st.expander("📚 View FAQ Knowledge Base"):
    st.dataframe(faq_df, use_container_width=True, hide_index=True)