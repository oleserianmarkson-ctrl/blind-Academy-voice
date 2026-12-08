import os
import io
import edge_tts
import google.generativeai as genai
from fastapi import FastAPI, Query
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-2.0-flash")

class AskRequest(BaseModel):
    prompt: Optional[str] = None
    question: Optional[str] = None
    message: Optional[str] = None
    text: Optional[str] = None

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
    audio_bytes = buffer.getvalue()
    return Response(content=audio_bytes, media_type="audio/mpeg")

@app.post("/ask")
async def ask(data: AskRequest):
    prompt = data.prompt or data.question or data.message or data.text or ""
    if not prompt:
        return {"answer": "Please ask a question."}
    result = model.generate_content(prompt)
    return {"answer": result.text}
