import os
import secrets

from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from groq import Groq

app = FastAPI(title="JARVISE AI")

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
APP_ACCESS_TOKEN = os.environ.get("APP_ACCESS_TOKEN")

TEXT_MODEL = "openai/gpt-oss-20b"

SYSTEM_MESSAGE = """
You are JARVISE, a helpful personal AI assistant.
Be friendly, clear, accurate and practical.
Explain technical instructions in simple steps.
The user's local time zone is Kenya, UTC+3.
"""

class ChatRequest(BaseModel):
    messages: list[dict]

@app.get("/")
def home():
    return {"status": "JARVISE AI is online"}

@app.post("/chat")
def chat(request: ChatRequest, x_app_token: str = Header(default="")):
    if not APP_ACCESS_TOKEN:
        raise HTTPException(status_code=503, detail="Server security is not configured.")

    if not secrets.compare_digest(x_app_token, APP_ACCESS_TOKEN):
        raise HTTPException(status_code=401, detail="Unauthorized")

    try:
        messages = [{"role": "system", "content": SYSTEM_MESSAGE}]

        for message in request.messages:
            if message.get("role") in ["user", "assistant"]:
                messages.append({
                    "role": message["role"],
                    "content": message.get("content", "")
                })

        response = client.chat.completions.create(
            model=TEXT_MODEL,
            messages=messages,
            max_completion_tokens=2048
        )

        return {"answer": response.choices[0].message.content}

    except Exception:
        raise HTTPException(status_code=500, detail="JARVISE could not generate a response.")
