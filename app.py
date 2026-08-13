"""
app.py — Streamlit front-end for the RAG Virtual Teacher.

Flow:
1. Sidebar: student enters the teacher's role/persona name, uploads a document,
   API key is read from st.secrets / .env (never typed in the UI in production).
2. "Learn" tab: step-by-step RAG chat with memory.
3. "Test Me" tab: teacher generates a quiz from the document, grades answers.
4. "Progress" tab: score history + scold/compliment verdict.
"""

import os
import streamlit as st
from engine import RAGEngine
from teacher import VirtualTeacher

st.set_page_config(page_title="Virtual Teacher", page_icon="📘", layout="wide")


# ---------- API key resolution (Streamlit Cloud / Render / local .env) ----------

def get_api_key() -> str:
    # st.secrets raises StreamlitSecretNotFoundError if no secrets.toml exists
    # at all (e.g. running locally without one) — fall back to env var / manual input.
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "")


# ---------- Session state init ----------

defaults = {
    "engine": None,
    "teacher": None,
    "doc_ready": False,
    "chat_history": [],   # for display only; teacher.memory holds the real LLM memory
    "quiz": [],
    "quiz_index": 0,
    "quiz_answers": [],
    "quiz_active": False,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ---------- Sidebar: setup ----------

with st.sidebar:
    st.header("📘 Set up your teacher")

    role_name = st.text_input(
        "Teacher's name / role",
        placeholder="e.g. Strict Physics Professor Mr. Mondal",
    )

    uploaded_file = st.file_uploader("Upload study material", type=["pdf", "txt"])

    api_key = get_api_key()
    if not api_key:
        api_key = st.text_input("Groq API key", type="password")

    if st.button("Start / Rebuild teacher", type="primary"):
        if not role_name:
            st.error("Please give your teacher a name or role first.")
        elif not uploaded_file:
            st.error("Please upload a document first.")
        elif not api_key:
            st.error("A Groq API key is required.")
        else:
            with st.spinner("Reading document and building knowledge base..."):
                engine = RAGEngine()
                text = engine.load_document(uploaded_file.read(), uploaded_file.name)
                num_chunks = engine.build_index(text)
                st.session_state.engine = engine
                st.session_state.teacher = VirtualTeacher(api_key, role_name)
                st.session_state.doc_ready = True
                st.session_state.chat_history = []
                st.session_state.quiz = []
                st.session_state.quiz_active = False
            st.success(f"Ready! Indexed {num_chunks} chunks from your document.")

    if st.session_state.doc_ready:
        st.divider()
        st.caption(f"Current teacher: **{st.session_state.teacher.role_name}**")
        if st.session_state.teacher.scores:
            st.caption(f"Test scores so far: {st.session_state.teacher.scores}")


# ---------- Main area ----------

st.title("🎓Virtual Teacher by Amit")

if not st.session_state.doc_ready:
    st.info("Set up your teacher in the sidebar: give a role name, upload a document, and click **Start**.")
    st.stop()

tab_learn, tab_test, tab_progress = st.tabs(["📖 Learn", "📝 Test Me", "📊 Progress"])

# ---------- Learn tab ----------

with tab_learn:
    st.caption("Teaches step by step. Say 'next' or ask a question to continue.")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask your teacher something, or say 'let's start'...")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                context_chunks = st.session_state.engine.retrieve(user_input, k=4)
                context = "\n---\n".join(context_chunks)
                reply = st.session_state.teacher.teach(user_input, context)
                st.markdown(reply)

        st.session_state.chat_history.append({"role": "assistant", "content": reply})

# ---------- Test tab ----------

with tab_test:
    st.caption("Generates a short quiz straight from your uploaded document.")

    col1, col2 = st.columns([1, 3])
    with col1:
        num_q = st.number_input("Number of questions", min_value=2, max_value=10, value=5)
        if st.button("Generate quiz"):
            with st.spinner("Writing your quiz..."):
                context_chunks = st.session_state.engine.retrieve(
                    "key concepts and important facts", k=6
                )
                context = "\n---\n".join(context_chunks)
                quiz = st.session_state.teacher.generate_quiz(context, num_questions=int(num_q))
            if not quiz:
                st.error("Couldn't generate a quiz — try again.")
            else:
                st.session_state.quiz = quiz
                st.session_state.quiz_index = 0
                st.session_state.quiz_answers = []
                st.session_state.quiz_active = True

    if st.session_state.quiz_active and st.session_state.quiz:
        i = st.session_state.quiz_index
        quiz = st.session_state.quiz

        if i < len(quiz):
            q = quiz[i]
            st.subheader(f"Question {i + 1} of {len(quiz)}")
            st.write(q["question"])
            answer = st.text_area("Your answer", key=f"ans_{i}")

            if st.button("Submit answer", key=f"submit_{i}"):
                with st.spinner("Grading..."):
                    result = st.session_state.teacher.grade_answer(
                        q["question"], q["answer"], answer
                    )
                st.session_state.quiz_answers.append(result)
                st.session_state.quiz_index += 1
                st.rerun()
        else:
            scores = [a["score"] for a in st.session_state.quiz_answers]
            final_score = round(sum(scores) / len(scores)) if scores else 0
            st.success(f"Test complete! Final score: {final_score}/100")

            for idx, (q, a) in enumerate(zip(quiz, st.session_state.quiz_answers)):
                with st.expander(f"Q{idx + 1}: {q['question']} — {a['score']}/100"):
                    st.write(f"**Feedback:** {a['feedback']}")
                    st.write(f"**Reference answer:** {q['answer']}")

            if st.button("Record this score & get teacher's verdict"):
                st.session_state.teacher.record_test_score(final_score)
                with st.spinner(f"{st.session_state.teacher.role_name} is reviewing your result..."):
                    verdict = st.session_state.teacher.progress_verdict()
                st.markdown(f"### 🗣️ {st.session_state.teacher.role_name} says:")
                st.markdown(verdict)
                st.session_state.quiz_active = False

# ---------- Progress tab ----------

with tab_progress:
    scores = st.session_state.teacher.scores
    if not scores:
        st.info("No tests taken yet. Head to the **Test Me** tab to take your first quiz.")
    else:
        st.line_chart(scores)
        st.write(f"Tests taken: {len(scores)}")
        st.write(f"Latest score: {scores[-1]}/100")
        st.write(f"Average score: {round(sum(scores) / len(scores))}/100")