import os
import json
import google.generativeai as genai
from dotenv import load_dotenv
import streamlit as st

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-flash-lite-latest")

st.title("AI Learning Companion")

tab1, tab2 = st.tabs(["Learn", "Quiz Me"])

# --- LEARN TAB ---
with tab1:
    st.subheader("Get a personalized explanation on any topic!")
    topic = st.text_input("What topic do you want to learn about?")
    level = st.selectbox("What is your level?", ["Beginner", "Intermediate", "Advanced"])

    if st.button("Explain!"):
        if topic:
            with st.spinner("Thinking..."):
                try:
                    prompt = f"Explain {topic} in simple terms for a {level} student."
                    response = model.generate_content(prompt)
                    st.write(response.text)
                except Exception as e:
                    st.error("Too many requests — please wait a moment and try again!")
        else:
            st.warning("Please enter a topic first!")

# --- QUIZ TAB ---
with tab2:
    st.subheader("Test your knowledge!")
    quiz_topic = st.text_input("What topic do you want to be quizzed on?")
    quiz_level = st.selectbox("Difficulty", ["Beginner", "Intermediate", "Advanced"])

    if st.button("Generate Quiz"):
        if quiz_topic:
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
                    st.session_state.score = 0
                    st.session_state.submitted = False
                except Exception as e:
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