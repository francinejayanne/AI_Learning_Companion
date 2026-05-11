import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = genai.GenerativeModel("gemini-flash-lite-latest")

topic = "photosynthesis"
prompt = f"Explain {topic} in simple terms for a beginner student."

response = model.generate_content(prompt)
print(response.text)