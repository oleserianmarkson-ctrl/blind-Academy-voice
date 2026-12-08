
import os
import io
import traceback
import edge_tts
import google.generativeai as genai
from fastapi import FastAPI, Query
from fastapi.responses import Response, JSONResponse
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

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-3.8-flash")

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
    try:
        result = model.generate_content(prompt)
        text = result.text.strip() if result.text else "No answer returned."
        return {"answer": text}
    except Exception as e:
        print("ASK ERROR:", e)
        traceback.print_exc()
        return JSONResponse(status_code=200, content={"answer": f"Gemini error: {e}"})
