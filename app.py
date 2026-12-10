import os
import io
import re
import asyncio
import edge_tts
from groq import Groq
from fastapi import FastAPI, Query
from fastapi.responses import Response, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
cache = {}

MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "qwen/qwen3-32b",
    "openai/gpt-oss-120b"
]

VOICES_EN = ["en-KE-AsiliaNeural", "en-KE-ChilembaNeural", "en-US-GuyNeural", "en-US-AriaNeural"]
VOICES_SW = ["sw-KE-ZuriNeural", "sw-KE-RafikiNeural", "sw-TZ-RehemaNeural", "sw-TZ-DaudiNeural"]
ALL_VOICES = VOICES_EN + VOICES_SW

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
    voice: Optional[str] = None
    rate: Optional[str] = "+0%"
    language: Optional[str] = None

class BRFRequest(BaseModel):
    text: str
    width: Optional[int] = 40
    grade: Optional[int] = 2
    language: Optional[str] = None

def clean_for_voice(text: str) -> str:
    text = re.sub(r'[*#_`>]+', '', text)
    text = re.sub(r'^\s*[-•]\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n{2,}', '\n', text)
    return text.strip()

def first_sentences(text: str, n: int = 4) -> str:
    clean = re.sub(r'\s+', ' ', text).strip()
    parts = re.findall(r'[^.!?]+[.!?]+', clean)
    if not parts:
        return clean[:800]
    return ' '.join(parts[:n]).strip()

def pick_voice(requested: Optional[str], text: str, language: Optional[str] = None) -> str:
    if requested and requested in ALL_VOICES:
        return requested
    lang = (language or "").lower().strip()
    if lang not in ("sw", "en"):
        if requested and requested.startswith("sw-"):
            lang = "sw"
        elif requested and requested.startswith("en-"):
            lang = "en"
        else:
            lang = "sw" if is_swahili_text(text) else "en"
    return VOICES_SW[0] if lang == "sw" else VOICES_EN[0]

def detect_lang(voice: str, language: str, question: str, context: str) -> str:
    # Voice has highest priority - this fixes Swahili voice answering in English
    if voice:
        if voice.startswith("sw-"):
            return "sw"
        if voice.startswith("en-"):
            return "en"
    lang = (language or "").lower().strip()
    if lang in ("sw", "en"):
        return lang
    if is_swahili_text(question):
        return "sw"
    if context and is_swahili_text(context):
        # Only use context if question is very short/ambiguous
        if len(question.split()) <= 3:
            return "sw"
    return "en" if not is_swahili_text(question) else "sw"

@app.get("/")
def home():
    return {"status": "Blind Academy Voice API is running", "voices_en": VOICES_EN, "voices_sw": VOICES_SW}

@app.get("/voices")
def voices():
    return {"en": VOICES_EN, "sw": VOICES_SW}

async def tts_stream(text: str, voice: str, rate: str):
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            yield chunk["data"]

@app.get("/tts")
async def tts_get(text: str = Query(...), voice: str = Query(None), rate: str = Query("+0%"), language: str = Query(None), first: bool = Query(False)):
    if first:
        text = first_sentences(text, 4)
    v = pick_voice(voice, text, language)
    return StreamingResponse(tts_stream(text, v, rate), media_type="audio/mpeg")

@app.post("/tts")
async def tts_post(data: TTSRequest):
    v = pick_voice(data.voice, data.text, data.language)
    return StreamingResponse(tts_stream(data.text, v, data.rate or "+0%"), media_type="audio/mpeg")

@app.post("/tts-first")
async def tts_first(data: TTSRequest):
    # Fast path: only first 3-4 sentences, plays immediately on upload
    text = first_sentences(data.text, 4)
    v = pick_voice(data.voice, text, data.language)
    return StreamingResponse(tts_stream(text, v, data.rate or "+0%"), media_type="audio/mpeg")

# ---------- BRAILLE ----------

WHOLE_WORDS_EN = {
    "and": "&", "for": "=", "of": "*", "the": "!",
    "with": ")", "child": ":", "shall": ";", "this": "<",
    "which": "?", "their": ">", "there": ">", "these": ">", "those": ">", "then": ">",
}

GROUP_SIGNS_EN = [
    ("ch", ":"), ("sh", ";"), ("th", "<"), ("wh", "?"),
    ("ed", "$"), ("er", ">"), ("ou", "("), ("ow", ")"),
    ("st", "/"), ("ing", "+"), ("ar", "_"), ("en", "^"),
]

DIGITS = {'1':'a','2':'b','3':'c','4':'d','5':'e','6':'f','7':'g','8':'h','9':'i','0':'j'}
PUNCT = {'.':'4', ',':'1', '-':'-', "'":"'", '"':'7'}

SWAHILI_WORDS = {
    "na","ya","wa","kwa","katika","ni","gani","lini","wapi","nini","sasa","leo",
    "kesho","asubuhi","jioni","usiku","somo","masomo","mwanafunzi","mwalimu",
    "shule","darasa","kitabu","silabi","eleza","taja","fafanua","kusudi","maana",
    "sababu","matokeo","mfano","kwanza","pili","tatu","nne","tano","sita","saba",
    "nane","tisa","kumi","moyo","mwili","chakula","maji","nyumbani","wazazi",
    "mtoto","watoto","watu","mtu","mazingira","ardhi","mti","mimea","wanyama",
    "historia","jiografia","biolojia","kemia","fizikia","hisabati","kiswahili",
    "kiingereza","lugha","maneno","sentensi","aya","hadithi","shairi","tamthilia"
}

def is_swahili_text(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return False
    sw_count = sum(1 for w in words if w in SWAHILI_WORDS)
    return sw_count >= 2 or (sw_count >= 1 and sw_count / max(len(words),1) > 0.15)

def base_to_brf_ascii(text: str) -> str:
    result = ""
    in_number = False
    contraction_chars = set("&=*!)%:;$><(?/_+^")
    for ch in text:
        if ch == '\n':
            in_number = False
            result += '\n'
        elif ch.isspace():
            in_number = False
            result += ' '
        elif ch in contraction_chars:
            in_number = False
            result += ch
        elif ch in DIGITS:
            if not in_number:
                result += '#'
                in_number = True
            result += DIGITS[ch]
        elif ch.isupper():
            in_number = False
            result += ',' + ch.lower()
        elif ch.islower():
            in_number = False
            result += ch
        elif ch in PUNCT:
            in_number = False
            result += PUNCT[ch]
        else:
            in_number = False
            result += ' '
    return result

def text_to_grade1_brf(text: str) -> str:
    return base_to_brf_ascii(text)

def text_to_grade2_brf_en(text: str) -> str:
    tokens = re.findall(r"[A-Za-z]+|[^A-Za-z\s]|\s+", text)
    out = []
    for tok in tokens:
        if tok.isspace():
            out.append(tok)
            continue
        if not tok.isalpha():
            out.append(tok)
            continue
        lower = tok.lower()
        if lower in WHOLE_WORDS_EN:
            prefix = ',' if tok.isupper() else ''
            out.append(prefix + WHOLE_WORDS_EN[lower])
            continue
        tmp = tok
        for sign_text, code in sorted(GROUP_SIGNS_EN, key=lambda x: -len(x[0])):
            pattern = re.compile(re.escape(sign_text), re.IGNORECASE)
            tmp = pattern.sub(code, tmp)
        out.append(tmp)
    contracted = "".join(out)
    return base_to_brf_ascii(contracted)

def wrap_lines(brf_text: str, width: int) -> str:
    lines = []
    for line in brf_text.split('\n'):
        line = re.sub(r' +', ' ', line).strip()
        if not line:
            lines.append('')
            continue
        tokens = line.split(' ')
        cur = ''
        for tok in tokens:
            if len(tok) > width:
                if cur:
                    lines.append(cur)
                    cur = ''
                for i in range(0, len(tok), width):
                    lines.append(tok[i:i+width])
                continue
            cand = f"{cur} {tok}" if cur else tok
            if len(cand) <= width:
                cur = cand
            else:
                lines.append(cur)
                cur = tok
        if cur:
            lines.append(cur)
    return "\r\n".join(lines)

@app.post("/brf")
async def brf(data: BRFRequest):
    width = data.width or 40
    text = data.text or ""
    lang = (data.language or "").lower().strip()
    if lang not in ("sw", "en"):
        lang = "sw" if is_swahili_text(text) else "en"
    grade = data.grade or 2
    if lang == "sw":
        raw = text_to_grade1_brf(text)
    else:
        if grade == 2:
            raw = text_to_grade2_brf_en(text)
        else:
            raw = text_to_grade1_brf(text)
    return {"brf": wrap_lines(raw, width), "language": lang, "grade_used": 1 if lang=="sw" else grade}

# ---------- ASK AI - FAST ----------

@app.post("/ask")
async def ask(data: AskRequest):
    raw_question = data.question or data.prompt or data.message or data.text or ""
    if not raw_question:
        return {"answer": "Please ask a question.", "language": "en"}
    
    lang = detect_lang(data.voice or "", data.language or "", raw_question, data.context or "")
    key = lang + ":" + raw_question.lower().strip() + ":" + (data.context or "")[:200].lower() + ":" + (data.voice or "")
    if key in cache:
        return {"answer": cache[key], "language": lang}

    lang_name = "Swahili" if lang == "sw" else "English"
    system_msg = (
        "You are a helpful teacher for blind students listening by voice. "
        "Answer in plain text only. No markdown, no asterisks, no hashes, no bullet symbols, no tables. "
        "Be accurate and factual. Use short simple sentences. "
        "If you list points, say directly: Number one, Number two, Number three. "
        "Do NOT say First, Second, Third. Do NOT say First I don't know, Second I don't know. Just give the answer directly. "
        f"CRITICAL: You MUST answer ONLY in {lang_name}. Do not use any other language at all. "
        f"This is mandatory because the selected voice is {'Swahili' if lang=='sw' else 'English'}."
    )
    
    context = (data.context or "").strip()
    if context:
        user_msg = f"Study notes:\n{context[:3500]}\n\nQuestion: {raw_question}"
    else:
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
                max_tokens=500
            )
            text = completion.choices[0].message.content.strip()
            if text:
                clean_text = clean_for_voice(text)
                cache[key] = clean_text
                return {"answer": clean_text, "language": lang}
        except Exception as e:
            print(f"{model_name} failed: {e}")
            await asyncio.sleep(1)
            continue

    return {"answer": "Sorry, the service is a little busy right now. Please wait a few seconds and ask again.", "language": lang}
