import os
import json
import google.generativeai as genai
from dotenv import load_dotenv
import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from pypdf import PdfReader

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-2.0-flash")

@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedder = load_embedder()

# --- SIDEBAR ---
with st.sidebar:
    st.title("AI Learning Companion")
    st.markdown("---")
    st.markdown("### About")
    st.info("This app uses Google Gemini AI to help you learn any topic, take quizzes, and ask questions about your own documents.")
    st.markdown("### Responsible AI")
    st.warning("This app is designed for educational use only. Inappropriate topics will be rejected.")
    st.markdown("---")
    st.markdown("### Learning History")
    if "history" not in st.session_state:
        st.session_state.history = []
    if st.session_state.history:
        for item in st.session_state.history:
            st.markdown(f"- {item}")
    else:
        st.caption("Nothing explored yet!")
    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

st.title("AI Learning Companion")
st.caption("Your personalized AI-powered study buddy")

tab1, tab2, tab3, tab4 = st.tabs(["Learn", "Quiz Me", "Ask My Document", "Prompt Comparison"])

BLOCKED_TOPICS = ["violence", "weapons", "drugs", "hate", "illegal", "explicit"]

def is_safe(text):
    return not any(word in text.lower() for word in BLOCKED_TOPICS)

# --- LEARN TAB ---
with tab1:
    st.subheader("Get a personalized explanation on any topic!")
    topic = st.text_input("What topic do you want to learn about?", key="learn_topic")
    level = st.selectbox("What is your level?", ["Beginner", "Intermediate", "Advanced"])

    if st.button("Explain!"):
        if topic:
            if not is_safe(topic):
                st.error("This topic is not allowed. Please enter an educational topic.")
            else:
                with st.spinner("Thinking..."):
                    try:
                        prompt = f"Explain {topic} in simple terms for a {level} student."
                        response = model.generate_content(prompt)
                        st.write(response.text)
                        st.session_state.history.append(f"Learned: {topic} ({level})")
                    except Exception:
                        st.error("Too many requests — please wait a moment and try again!")
        else:
            st.warning("Please enter a topic first!")

# --- QUIZ TAB ---
with tab2:
    st.subheader("Test your knowledge!")
    quiz_topic = st.text_input("What topic do you want to be quizzed on?", key="quiz_topic")
    quiz_level = st.selectbox("Difficulty", ["Beginner", "Intermediate", "Advanced"])

    if st.button("Generate Quiz"):
        if quiz_topic:
            if not is_safe(quiz_topic):
                st.error("This topic is not allowed. Please enter an educational topic.")
            else:
                with st.spinner("Generating quiz..."):
                    try:
                        prompt = f"""
                        Create a 3-question multiple choice quiz about {quiz_topic} for a {quiz_level} student.
                        Return ONLY a JSON array, no extra text, in this exact format:
                        [
                            {{
                                "question": "Question here?",
                                "options": ["A) option1", "B) option2", "C) option3", "D) option4"],
                                "answer": "A) option1"
                            }}
                        ]
                        """
                        response = model.generate_content(prompt)
                        clean = response.text.strip().replace("```json", "").replace("```", "")
                        questions = json.loads(clean)
                        st.session_state.questions = questions
                        st.session_state.history.append(f"Quiz: {quiz_topic} ({quiz_level})")
                    except Exception:
                        st.error("Too many requests — please wait a moment and try again!")
        else:
            st.warning("Please enter a topic first!")

    if "questions" in st.session_state:
        answers = []
        for i, q in enumerate(st.session_state.questions):
            st.markdown(f"**Q{i+1}: {q['question']}**")
            choice = st.radio("", q["options"], key=f"q{i}")
            answers.append((choice, q["answer"]))

        if st.button("Submit Answers"):
            score = sum(1 for chosen, correct in answers if chosen == correct)
            st.success(f"You scored {score} out of {len(answers)}!")
            for i, (chosen, correct) in enumerate(answers):
                if chosen == correct:
                    st.write(f"✅ Q{i+1}: Correct!")
                else:
                    st.write(f"❌ Q{i+1}: Wrong! Correct answer: {correct}")

# --- RAG TAB ---
with tab3:
    st.subheader("Ask questions about your own document!")
    uploaded_file = st.file_uploader("Upload a PDF or TXT file", type=["pdf", "txt"])

    if uploaded_file:
        if uploaded_file.type == "application/pdf":
            reader = PdfReader(uploaded_file)
            text = " ".join(page.extract_text() for page in reader.pages)
        else:
            text = uploaded_file.read().decode("utf-8")

        chunk_size = 500
        chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

        with st.spinner("Processing document..."):
            embeddings = embedder.encode(chunks)
            index = faiss.IndexFlatL2(embeddings.shape[1])
            index.add(np.array(embeddings))
            st.session_state.chunks = chunks
            st.session_state.index = index
        st.success(f"Document ready! ({len(chunks)} chunks indexed)")
        st.session_state.history.append(f"Document: {uploaded_file.name}")

    if "index" in st.session_state:
        question = st.text_input("Ask a question about your document:")
        if st.button("Ask"):
            if question:
                with st.spinner("Searching document..."):
                    try:
                        q_embedding = embedder.encode([question])
                        _, indices = st.session_state.index.search(np.array(q_embedding), k=3)
                        context = " ".join(st.session_state.chunks[i] for i in indices[0])
                        prompt = f"Based on this context:\n{context}\n\nAnswer this question: {question}"
                        response = model.generate_content(prompt)
                        st.write(response.text)
                        st.session_state.history.append(f"Asked: {question}")
                    except Exception:
                        st.error("Too many requests — please wait a moment and try again!")
            else:
                st.warning("Please enter a question!")

                # --- PROMPT COMPARISON TAB ---
with tab4:
    st.subheader("Compare how different prompts affect AI responses!")
    st.caption("Enter a topic and see how Beginner vs Advanced prompts produce different outputs side by side.")

    compare_topic = st.text_input("Enter a topic to compare:", key="compare_topic")

    if st.button("Compare Prompts"):
        if compare_topic:
            if not is_safe(compare_topic):
                st.error("This topic is not allowed. Please enter an educational topic.")
            else:
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("### Beginner Prompt")
                    st.code(f"Explain {compare_topic} in simple terms for a Beginner student.", language="text")
                    with st.spinner("Generating beginner response..."):
                        try:
                            prompt_b = f"Explain {compare_topic} in simple terms for a Beginner student."
                            response_b = model.generate_content(prompt_b)
                            st.markdown(
                                f"<div style='background:white; border-radius:12px; padding:20px; "
                                f"border-left: 4px solid #3b82f6; min-height:200px;'>{response_b.text}</div>",
                                unsafe_allow_html=True
                            )
                        except Exception:
                            st.error("Too many requests — please wait and try again!")

                with col2:
                    st.markdown("### Advanced Prompt")
                    st.code(f"Explain {compare_topic} in depth for an Advanced student. Use technical terminology.", language="text")
                    with st.spinner("Generating advanced response..."):
                        try:
                            prompt_a = f"Explain {compare_topic} in depth for an Advanced student. Use technical terminology, include underlying mechanisms, and assume prior knowledge."
                            response_a = model.generate_content(prompt_a)
                            st.markdown(
                                f"<div style='background:white; border-radius:12px; padding:20px; "
                                f"border-left: 4px solid #f97316; min-height:200px;'>{response_a.text}</div>",
                                unsafe_allow_html=True
                            )
                        except Exception:
                            st.error("Too many requests — please wait and try again!")

                st.session_state.history.append(f"Compared prompts: {compare_topic}")
        else:
            st.warning("Please enter a topic first!")