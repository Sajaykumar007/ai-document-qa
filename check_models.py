import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

print("✅ Fetching available models for your API key...\n")
models = client.models.list()
for model in models.data:
    # Filter to show only popular chat models
    if any(x in model.id.lower() for x in ["llama", "gemma", "mixtral", "qwen"]):
        print(f"👉 {model.id}")