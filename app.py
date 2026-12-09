import os
import io
import re
import asyncio
import edge_tts
from groq import Groq
from fastapi import FastAPI, Query
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
cache = {}

MODELS = [
    "llama-3.3-70b-versatile",
    "qwen/qwen3-32b",
    "openai/gpt-oss-120b"
]

class AskRequest(BaseModel):
    prompt: Optional[str] = None
    question: Optional[str] = None
    message: Optional[str] = None
    text: Optional[str] = None

def clean_for_voice(text: str) -> str:
    text = re.sub(r'[*#_`>]+', '', text)
    text = re.sub(r'^\s*[-•]\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n{2,}', '\n', text)
    return text.strip()

@app.get("/")
def home():
    return {"status": "Blind Academy Voice API is running"}

@app.get("/tts")
async def tts(text: str = Query(...), voice: str = Query("en-KE-ChilembaNeural")):
    communicate = edge_tts.Communicate(text, voice)
    buffer = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buffer.write(chunk["data"])
    return Response(content=buffer.getvalue(), media_type="audio/mpeg")

@app.post("/ask")
async def ask(data: AskRequest):
    prompt = data.prompt or data.question or data.message or data.text or ""
    if not prompt:
        return {"answer": "Please ask a question."}
    
    key = prompt.lower().strip()
    if key in cache:
        return {"answer": cache[key]}

    voice_prompt = (
        "Answer in plain text only for blind students listening by voice. "
        "No markdown, no asterisks, no hashes, no bullet symbols, no tables. "
        "Be accurate and factual. Use short simple sentences. "
        "Use numbered points like: First, Second, Third. "
        "IMPORTANT LANGUAGE RULE: Answer in the SAME language as the user's question. "
        "If the question is in Swahili, answer fully in Swahili only. "
        "If the question is in English, answer fully in English only. "
        "Do not mix languages. "
        "Question: " + prompt
    )

    for model_name in MODELS:
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": voice_prompt}],
                temperature=0.3,
                max_tokens=800
            )
            text = completion.choices[0].message.content.strip()
            if text:
                clean_text = clean_for_voice(text)
                cache[key] = clean_text
                return {"answer": clean_text}
        except Exception as e:
            print(f"{model_name} failed: {e}")
            await asyncio.sleep(1)
            continue

    return {"answer": "Sorry, the service is a little busy right now. Please wait a few seconds and ask again."}
