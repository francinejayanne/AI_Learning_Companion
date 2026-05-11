import os
import google.generativeai as genai
from dotenv import load_dotenv
import streamlit as st

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-flash-lite-latest")

st.title("AI Learning Companion")
st.write("Get a personalized explanation on any topic!")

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
                st.error("⚠️ Too many requests — please wait a moment and try again!")
    else:
        st.warning("Please enter a topic first!")