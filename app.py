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
    voice: Optional[str] = None
    language: Optional[str] = None
    context: Optional[str] = None

class TTSRequest(BaseModel):
    text: str
    voice: Optional[str] = "en-KE-ChilembaNeural"
    rate: Optional[str] = "+0%"

class BRFRequest(BaseModel):
    text: str
    width: Optional[int] = 40
    grade: Optional[int] = 2

def clean_for_voice(text: str) -> str:
    text = re.sub(r'[*#_`>]+', '', text)
    text = re.sub(r'^\s*[-•]\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n{2,}', '\n', text)
    return text.strip()

@app.get("/")
def home():
    return {"status": "Blind Academy Voice API is running"}

@app.get("/tts")
async def tts_get(text: str = Query(...), voice: str = Query("en-KE-ChilembaNeural"), rate: str = Query("+0%")):
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    buffer = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buffer.write(chunk["data"])
    return Response(content=buffer.getvalue(), media_type="audio/mpeg")

@app.post("/tts")
async def tts_post(data: TTSRequest):
    communicate = edge_tts.Communicate(data.text, data.voice or "en-KE-ChilembaNeural", rate=data.rate or "+0%")
    buffer = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buffer.write(chunk["data"])
    return Response(content=buffer.getvalue(), media_type="audio/mpeg")

@app.post("/brf")
async def brf(data: BRFRequest):
    return {"brf": data.text}

@app.post("/ask")
async def ask(data: AskRequest):
    raw_question = data.question or data.prompt or data.message or data.text or ""
    if not raw_question:
        return {"answer": "Please ask a question."}
    
    voice = data.voice or ""
    lang = data.language or ""
    if not lang:
        if voice.startswith("sw-"):
            lang = "sw"
        elif voice:
            lang = "en"
        else:
            low = " " + raw_question.lower() + " "
            sw_words = [" ni ", " na ", " ya ", " wa ", " kwa ", " katika ", " gani ", " lini ", " wapi ", " silabi ", " eleza "]
            lang = "sw" if any(w in low for w in sw_words) else "en"
    
    lang = lang.lower().strip()
    if lang not in ("sw", "en"):
        lang = "sw" if voice.startswith("sw-") else "en"

    key = lang + ":" + raw_question.lower().strip() + ":" + (data.context or "")[:200].lower()
    if key in cache:
        return {"answer": cache[key]}

    lang_name = "Swahili" if lang == "sw" else "English"
    system_msg = (
        "You are a helpful teacher for blind students listening by voice. "
        "Answer in plain text only. No markdown, no asterisks, no hashes, no bullet symbols, no tables. "
        "Be accurate and factual. Use short simple sentences. Use numbered points like: First, Second, Third. "
        f"CRITICAL: You MUST answer ONLY in {lang_name}. Do not use any other language at all."
    )
    
    context = (data.context or "").strip()
    if context:
        user_msg = f"Study notes:\n{context[:3500]}\n\nQuestion: {raw_question}"
    else:
        # strip the frontend language directive wrapper if present in prompt
        user_msg = raw_question

    for model_name in MODELS:
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg}
                ],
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
