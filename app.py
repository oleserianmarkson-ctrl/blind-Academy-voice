import asyncio
import base64
import hashlib
import io
import os
import re
from typing import List, Tuple

import docx
import edge_tts
import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from groq import AsyncGroq
from pydantic import BaseModel
from PyPDF2 import PdfReader

app = FastAPI(title="Blind Voice 254 / Blind Academy Backend", version="2.6.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
GROQ_TIMEOUT = float(os.getenv("GROQ_TIMEOUT", "15.0"))
OPENROUTER_TIMEOUT = float(os.getenv("OPENROUTER_TIMEOUT", "18.0"))
client = AsyncGroq(api_key=GROQ_API_KEY, timeout=GROQ_TIMEOUT) if GROQ_API_KEY else None

QA_CACHE: dict[str, str] = {}
AUDIO_CACHE: dict[str, bytes] = {}
MAX_QA_CACHE = 200
MAX_AUDIO_CACHE = 120

# Groq - fastest first, production models only
_env_models = [m.strip() for m in os.getenv("GROQ_MODELS", "").split(",") if m.strip()]
MODELS = _env_models or [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
]

# OpenRouter - real free models only, no fake "openrouter/free"
_env_or_models = [m.strip() for m in os.getenv("OPENROUTER_MODELS", "").split(",") if m.strip()]
OPENROUTER_MODELS = _env_or_models or [
    "google/gemma-3-27b-it:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "deepseek/deepseek-chat-v3-0324:free",
]

# OpenRouter vision fallback - Gemma 3 can see images
_env_or_vision = [m.strip() for m in os.getenv("OPENROUTER_VISION_MODELS", "").split(",") if m.strip()]
OPENROUTER_VISION_MODELS = _env_or_vision or [
    "google/gemma-3-27b-it:free",
]

_env_vision = [m.strip() for m in os.getenv("GROQ_VISION_MODEL", "").split(",") if m.strip()]
VISION_MODELS = _env_vision or [
    "qwen/qwen3.8-27b",
]

@app.get("/")
def home():
    return {"status": "Blind Voice 254 backend running"}

@app.get("/ping")
def ping():
    return {"ok": True}

class TTSRequest(BaseModel):
    text: str
    voice: str = "en-KE-AsiliaNeural"
    language: str = "en"
    speed: float = 1.0

# ===== SPELLABLE vs READABLE =====
SPELLABLE = {
    "KCSE", "KCPE", "CRE", "IRE", "HRE", "CBC", "CBE", "KNEC", "TSC",
    "KUCCPS", "HIV", "AIDS", "DNA", "RNA", "BBC", "USA", "UK", "UN",
    "NGO", "MP", "MCA", "ICT", "PE", "PP1", "PP2", "ECDE",
}

REPLACEMENTS = [
    ("e.g.", "for example"),
    ("i.e.", "that is"),
    ("etc.", "and so on"),
    ("vs.", "versus"),
    ("Dr.", "Doctor"),
    ("Mr.", "Mister"),
    ("Mrs.", "Misses"),
    ("St.", "Saint"),
    ("&", " and "),
    ("@", " at "),
    ("#", " number "),
    ("_", " "),
    ("/", " or "),
]

DOT_ACRONYM_RE = re.compile(r"\b([A-Za-z])(?:\.([A-Za-z])){1,7}\.?")
ALNUM_CODE_RE = re.compile(r"^([^A-Za-z0-9]*)([A-Za-z]{1,8})(\d+)([^A-Za-z0-9]*)$")
ALPHA_ONLY_RE = re.compile(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)$")

def _clean_single_paragraph(para: str) -> str:
    t = para
    for old, new in REPLACEMENTS:
        t = t.replace(old, new)
    t = DOT_ACRONYM_RE.sub(lambda m: re.sub(r"[^A-Za-z]", "", m.group(0)).upper(), t)
    out_words = []
    for w in t.split():
        alnum_m = ALNUM_CODE_RE.match(w)
        if alnum_m:
            prefix, letters, digits, suffix = alnum_m.groups()
            upper_letters = letters.upper()
            if upper_letters in SPELLABLE or f"{upper_letters}{digits}" in SPELLABLE:
                spelled = " ".join(list(upper_letters)) + " " + " ".join(list(digits))
                out_words.append(f"{prefix}{spelled}{suffix}".strip())
                continue
        alpha_m = ALPHA_ONLY_RE.match(w)
        if alpha_m:
            prefix, letters, suffix = alpha_m.groups()
            upper_letters = letters.upper()
            if upper_letters in SPELLABLE:
                spelled = " ".join(list(upper_letters))
                out_words.append(f"{prefix}{spelled}{suffix}".strip())
                continue
        out_words.append(w)
    return re.sub(r"[ \t]+", " ", " ".join(out_words)).strip()

def clean_for_speech(text: str) -> str:
    raw_paras = re.split(r"\r?\n+", text)
    cleaned_paras = []
    for p in raw_paras:
        p_strip = p.strip()
        if p_strip:
            cleaned_paras.append(_clean_single_paragraph(p_strip))
    return "\n".join(cleaned_paras)

# ===== EXPRESSIVE TONE & PROSODY PROFILES (EN + SW) =====
EMOTIONS = {
    "hurt": {"words": ["hurt","pain","sad","death","died","loss","cry","lonely","grief","funeral","sick","hospital","suffering","heartbreak","maumivu","huzuni","kifo","kilio","ugonjwa","pole","mateso","upweke"], "profile": {"rate": -16, "pitch": "-12Hz", "volume": "-7%"}},
    "love": {"words": ["love","loved","romance","wedding","marriage","family","friend","kindness","upendo","mapenzi","familia","rafiki","mpendwa"], "profile": {"rate": -7, "pitch": "+5Hz", "volume": "-4%"}},
    "happy": {"words": ["happy","joy","celebrate","success","win","party","birthday","graduation","furaha","sherehe","ushindi","kuhitimu"], "profile": {"rate": +11, "pitch": "+9Hz", "volume": "+2%"}},
    "angry": {"words": ["angry","anger","fight","conflict","war","injustice","corruption","protest","hasira","vita","dhuluma","rushwa"], "profile": {"rate": +6, "pitch": "-9Hz", "volume": "+5%"}},
    "fear": {"words": ["fear","scared","afraid","anxiety","worry","stress","panic","danger","hofia","wasiwasi","hatari","oga"], "profile": {"rate": -12, "pitch": "-7Hz", "volume": "-6%"}},
    "hope": {"words": ["hope","faith","believe","dream","future","courage","brave","matumaini","imani","ndoto","ujasiri"], "profile": {"rate": +4, "pitch": "+6Hz", "volume": "+1%"}},
    "motivation": {"words": ["motivation","inspire","discipline","hard work","never give up","achieve","goal","bidii","malengo","motisha"], "profile": {"rate": +9, "pitch": "+7Hz", "volume": "+4%"}},
    "professional": {"words": ["professional","business","law","contract","policy","procedure","formal","meeting","company","management","finance","kazi","sheria","biashara","kampuni"], "profile": {"rate": +2, "pitch": "-2Hz", "volume": "+0%"}},
    "religious": {"words": ["god","jesus","bible","quran","prayer","church","mosque","spirit","holy","mungu","yesu","biblia","sala","kanisa","msikiti","roho","maombi"], "profile": {"rate": -9, "pitch": "-6Hz", "volume": "-5%"}},
    "science": {"words": ["photosynthesis","biology","chemistry","physics","atom","cell","energy","experiment","sayansi","biolojia","kemia","fizikia"], "profile": {"rate": -4, "pitch": "-2Hz", "volume": "+1%"}},
    "history": {"words": ["history","ancient","colonial","independence","king","empire","historia","uhuru","ukoloni"], "profile": {"rate": -3, "pitch": "-4Hz", "volume": "-1%"}},
    "important": {"words": ["important","exam","must remember","definition","crucial","key point","note that","muhimu","mtihani","kumbuka"], "profile": {"rate": -10, "pitch": "-7Hz", "volume": "+4%"}},
    "example": {"words": ["example","for instance","imagine","mfano","hadithi"], "profile": {"rate": +8, "pitch": "+6Hz", "volume": "+1%"}},
    "summary": {"words": ["summary","conclusion","in short","muhtasari","hitimisho"], "profile": {"rate": -5, "pitch": "-4Hz", "volume": "-2%"}},
}

DEFAULT_PROFILE = {"rate": 0, "pitch": "+0Hz", "volume": "+0%"}
QUESTION_PROFILE = {"rate": +3, "pitch": "+11Hz", "volume": "+2%"}
PIVOT_PROFILE = {"rate": -6, "pitch": "-3Hz", "volume": "+2%"}

PIVOT_RE = re.compile(r"\b(however|but|therefore|meaning|in contrast|on the other hand|lakini|kwa hiyo|yaani)\b", re.IGNORECASE)
QUESTION_START_RE = re.compile(r"^(what|why|how|when|where|who|which|can|could|would|should|is|are|do|does|nini|kwa nini|vipi|lini|wapi|nani)\b", re.IGNORECASE)

def detect_mood(text: str) -> str:
    t = text.lower()
    for name, data in EMOTIONS.items():
        if any(re.search(rf"\b{re.escape(k)}\b", t) for k in data["words"]):
            return name
    return "normal"

def get_beat_profile(beat: str, paragraph_mood: str) -> dict:
    s = beat.strip()
    s_mood = detect_mood(s)
    if s_mood != "normal":
        return EMOTIONS[s_mood]["profile"]
    if s.endswith("?") or QUESTION_START_RE.match(s):
        return QUESTION_PROFILE
    if PIVOT_RE.search(s):
        return PIVOT_PROFILE
    if paragraph_mood in EMOTIONS:
        return EMOTIONS[paragraph_mood]["profile"]
    return DEFAULT_PROFILE

def speed_to_rate(speed: float, emotion_offset: int) -> str:
    base = int((speed - 1.0) * 100)
    total = max(-50, min(100, base + emotion_offset))
    return f"{total:+d}%"

def shape_natural_pauses(text: str) -> str:
    t = text.replace(":", ": ... ")
    t = t.replace(";", "; ... ")
    t = re.sub(r"\s+[—–-]\s+", " ... ", t)
    t = re.sub(r",\s+", ", .. ", t)
    return t

def split_into_beats(paragraph: str) -> List[str]:
    sentences = re.findall(r"[^.!?]+[.!?]+|[^.!?]+$", paragraph)
    beats: List[str] = []
    for raw_s in sentences:
        s = raw_s.strip()
        if not s:
            continue
        clauses = re.split(r"(?<=[,;:])\s+|\s+[—–-]\s+", s)
        buf = ""
        for cl in clauses:
            cl = cl.strip()
            if not cl:
                continue
            if len(buf) + len(cl) + 1 <= 155:
                buf = f"{buf} {cl}".strip()
            else:
                if buf:
                    beats.append(buf)
                buf = cl
        if buf:
            beats.append(buf)
    return beats

async def synth_segment(text: str, voice: str, rate: str, pitch: str, volume: str) -> bytes:
    comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, volume=volume)
    buf = io.BytesIO()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()

async def _run_tasks_in_batches(tasks: List, batch_size: int = 5) -> List[bytes]:
    results: List[bytes] = []
    for i in range(0, len(tasks), batch_size):
        batch = tasks[i : i + batch_size]
        batch_res = await asyncio.gather(*batch)
        results.extend(batch_res)
    return results

async def speak(text: str, voice: str, with_intro: bool = False, speed: float = 1.0) -> bytes:
    cache_key = hashlib.sha256(f"{voice}|{with_intro}|{speed:.2f}|{text}".encode()).hexdigest()
    if cache_key in AUDIO_CACHE:
        return AUDIO_CACHE[cache_key]
    cleaned_full = clean_for_speech(text)
    if not cleaned_full:
        return b""
    is_sw = voice.startswith("sw-")
    paragraphs = [p.strip() for p in cleaned_full.split("\n") if p.strip()] or [cleaned_full]
    grouped_blocks: List[Tuple[dict, str]] = []
    for para in paragraphs:
        current_mood = detect_mood(para)
        for beat in split_into_beats(para):
            prof = get_beat_profile(beat, current_mood)
            paced = shape_natural_pauses(beat) + " ... "
            if grouped_blocks and grouped_blocks[-1][0] == prof and len(grouped_blocks[-1][1]) + len(paced) <= 220:
                grouped_blocks[-1] = (prof, grouped_blocks[-1][1] + paced)
            else:
                grouped_blocks.append((prof, paced))
    tasks = []
    if with_intro:
        intro = "Karibu Blind Academy. ... Tuanze pamoja. ... " if is_sw else "Welcome to Blind Academy. ... Let's walk through this together. ... "
        tasks.append(synth_segment(intro, voice, speed_to_rate(speed, +3), "+3Hz", "+0%"))
    for prof, block_text in grouped_blocks:
        rate = speed_to_rate(speed, prof["rate"])
        tasks.append(synth_segment(block_text, voice, rate, prof["pitch"], prof["volume"]))
    segments = await _run_tasks_in_batches(tasks, batch_size=5)
    result = b"".join(seg for seg in segments if seg)
    if len(AUDIO_CACHE) >= MAX_AUDIO_CACHE:
        AUDIO_CACHE.pop(next(iter(AUDIO_CACHE)))
    AUDIO_CACHE[cache_key] = result
    return result

@app.get("/tts")
async def tts_get(text: str, voice: str = "en-KE-AsiliaNeural", language: str = "en", speed: float = 1.0):
    try:
        audio = await speak(text, voice, with_intro=False, speed=speed)
        return Response(content=audio, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/tts")
async def tts_post(req: TTSRequest):
    try:
        audio = await speak(req.text, req.voice, with_intro=False, speed=req.speed)
        return Response(content=audio, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/tts-first")
async def tts_first(req: TTSRequest):
    try:
        clean = re.sub(r"\s+", " ", req.text).strip()
        parts = re.findall(r"[^.!?]+[.!?]+", clean) or [clean]
        first = " ".join(parts[:2])[:280]
        audio = await speak(first, req.voice, with_intro=True, speed=req.speed)
        return Response(content=audio, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    try:
        data = await file.read()
        name = (file.filename or "").lower()
        if name.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(data))
            text = "".join(f"\nPage {i}\n{p.extract_text() or ''}\n" for i, p in enumerate(reader.pages, start=1))
        elif name.endswith(".docx"):
            doc = docx.Document(io.BytesIO(data))
            text = "\n".join(p.text for p in doc.paragraphs)
        else:
            text = data.decode("utf-8", errors="ignore")
        return {"text": text, "filename": file.filename}
    except Exception as e:
        raise HTTPException(400, str(e))

class AskRequest(BaseModel):
    question: str
    context: str = ""
    voice: str = "en-KE-AsiliaNeural"
    language: str = "en"

def _store_qa_cache(key: str, answer: str) -> None:
    if len(QA_CACHE) >= MAX_QA_CACHE:
        QA_CACHE.pop(next(iter(QA_CACHE)))
    QA_CACHE[key] = answer

# ===== OPENROUTER HELPERS - for /ask and /describe =====
def _openrouter_headers():
    return {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://blind-academy.onrender.com",
        "X-Title": "Blind Academy",
    }

async def _ask_openrouter(system: str, prompt: str) -> str:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not configured")
    last_err = None
    async with httpx.AsyncClient(timeout=OPENROUTER_TIMEOUT) as http_client:
        for or_model in OPENROUTER_MODELS:
            try:
                resp = await http_client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=_openrouter_headers(),
                    json={"model": or_model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}], "temperature": 0.35, "max_tokens": 160},
                )
                resp.raise_for_status()
                data = resp.json()
                ans = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                if ans:
                    return ans
                last_err = f"Empty response from {or_model}"
            except Exception as e:
                last_err = f"{or_model}: {e}"
                continue
    raise RuntimeError(last_err or "OpenRouter free models unavailable")

async def _describe_openrouter(prompt: str, image_url_full: str, max_tok: int) -> str:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not configured")
    last_err = None
    async with httpx.AsyncClient(timeout=OPENROUTER_TIMEOUT) as http_client:
        for or_model in OPENROUTER_VISION_MODELS:
            try:
                resp = await http_client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=_openrouter_headers(),
                    json={"model": or_model, "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": image_url_full}}]}], "temperature": 0.2, "max_tokens": max_tok},
                )
                resp.raise_for_status()
                data = resp.json()
                ans = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                if ans:
                    return ans
                last_err = f"Empty response from {or_model}"
            except Exception as e:
                last_err = f"{or_model}: {e}"
                continue
    raise RuntimeError(last_err or "OpenRouter vision unavailable")

@app.post("/ask")
async def ask(req: AskRequest):
    if not client and not OPENROUTER_API_KEY:
        raise HTTPException(500, "GROQ_API_KEY or OPENROUTER_API_KEY is not configured")
    is_sw = req.language == "sw" or req.voice.startswith("sw-")
    ctx = (req.context or "")[:1500]
    key = hashlib.sha256(f"{req.question}|{ctx}|{'sw' if is_sw else 'en'}".encode()).hexdigest()
    if key in QA_CACHE:
        return {"answer": QA_CACHE[key], "cached": True}
    if is_sw:
        system = "Wewe ni mwalimu msaada kwa wanafunzi wasioona Kenya. Jibu kwa Kiswahili rahisi kinachotiririka katika sentensi za kawaida zilizotenganishwa kwa koma na nukta. USITUMIE nambari au bullet points. Andika kama mazungumzo mafupi ya sentensi 2-3."
    else:
        system = "You are a warm, helpful teacher for blind students in Kenya. Answer in simple, natural spoken English sentences separated by commas and full stops. Do NOT use numbering or bullet points. Keep it to 2-3 clear conversational sentences."
    prompt = f"Context:\n{ctx}\n\nQuestion: {req.question}\n\nAnswer briefly in flowing spoken sentences:"
    last_err = None
    if client:
        for model in MODELS:
            try:
                comp = await asyncio.wait_for(
                    client.chat.completions.create(model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}], temperature=0.35, max_tokens=160),
                    timeout=GROQ_TIMEOUT + 2.0,
                )
                ans = (comp.choices[0].message.content or "").strip()
                if ans:
                    _store_qa_cache(key, ans)
                    return {"answer": ans, "cached": False, "provider": "groq"}
            except Exception as e:
                last_err = f"groq/{model}: {e}"
                continue
    if OPENROUTER_API_KEY:
        try:
            ans = await _ask_openrouter(system, prompt)
            _store_qa_cache(key, ans)
            return {"answer": ans, "cached": False, "provider": "openrouter"}
        except Exception as e:
            last_err = f"openrouter: {e}"
    raise HTTPException(503, f"AI busy: {last_err}")

EN_G1 = {"a": "a","b": "b","c": "c","d": "d","e": "e","f": "f","g": "g","h": "h","i": "i","j": "j","k": "k","l": "l","m": "m","n": "n","o": "o","p": "p","q": "q","r": "r","s": "s","t": "t","u": "u","v": "v","w": "w","x": "x","y": "y","z": "z","1": "a","2": "b","3": "c","4": "d","5": "e","6": "f","7": "g","8": "h","9": "i","0": "j"," ": " ",".": ",",",": ",", "?": "?","'": "'","-": "-"}
EN_G2 = dict(EN_G1)
EN_G2.update({"and": "&","for": "(","of": "<","the": "!","with": ")","ch": "CH","sh": "SH","th": "TH","wh": "WH","ed": "ED","er": "ER","ou": "OU","ow": "OW","ing": "ING","st": "ST","ar": "AR","en": "EN","in": "IN"})
SW_G1 = dict(EN_G1)
SW_G1.update({"ch": "ch","sh": "sh","ny": "ny","ng": "ng"})

class BRFRequest(BaseModel):
    text: str
    width: int = 40
    grade: int = 2
    language: str = "en"

def to_brf_text(text: str, width: int, grade: int, language: str):
    lines, cur = [], ""
    table = SW_G1 if language == "sw" else (EN_G2 if grade == 2 else EN_G1)
    grade_used = 1 if language == "sw" else grade
    sorted_keys = sorted(table.keys(), key=len, reverse=True)
    for w in text.split():
        ww = w.lower()
        out, i = "", 0
        while i < len(ww):
            found = next((k for k in sorted_keys if ww.startswith(k, i)), None)
            if found:
                out += table[found]
                i += len(found)
            else:
                i += 1
        if len(cur) + len(out) + 1 > width:
            if cur:
                lines.append(cur)
            cur = out
        else:
            cur = f"{cur} {out}".strip()
    if cur:
        lines.append(cur)
    return "\n".join(lines), grade_used

@app.post("/brf")
def brf(req: BRFRequest):
    brf_text, grade_used = to_brf_text(req.text, req.width, req.grade, req.language)
    return {"brf": brf_text, "grade_used": grade_used, "language": req.language, "width": req.width}

class DescribeRequest(BaseModel):
    image: str
    mode: str = "short"
    language: str = "en"

@app.post("/describe")
async def describe(req: DescribeRequest):
    if not client and not OPENROUTER_API_KEY:
        raise HTTPException(500, "GROQ_API_KEY or OPENROUTER_API_KEY is not configured")
    try:
        img_data = req.image
        if "," in img_data:
            header, img_data = img_data.split(",", 1)
        else:
            header = "data:[STRIPPED]
        try:
            base64.b64decode(img_data[:100])
        except Exception:
            raise HTTPException(400, "Invalid image data")
        is_sw = req.language == "sw"
        if req.mode == "short":
            prompt = "Wewe ni macho ya mwanafunzi asiyeona. Angalia picha. Jibu Kiswahili kifupi sana, maneno 8 au chini. Mfano: Kitabu. Biolojia. Ukurasa 12." if is_sw else "You are eyes for a blind student. Look at image. Answer VERY SHORT, max 8 words. Example: Book. Biology. Page 12."
            max_tok = 90
        else:
            prompt = "Wewe ni macho ya mwanafunzi asiyeona. Eleza picha kwa Kiswahili rahisi kinachotiririka. Sema kilicho mbele, soma maandishi neno kwa neno, na vitu muhimu. Sentensi fupi wazi." if is_sw else "You are eyes for a blind student. Describe image in simple flowing English. Say what is in front, read any text word by word, mention important objects. Short clear sentences."
            max_tok = 500
        last_err = None
        # 1. Try Groq vision first
        if client:
            for v_model in VISION_MODELS:
                try:
                    comp = await asyncio.wait_for(
                        client.chat.completions.create(model=v_model, messages=[{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": f"{header},{img_data}"}}]}], temperature=0.2, max_tokens=max_tok),
                        timeout=GROQ_TIMEOUT + 2.0,
                    )
                    desc = (comp.choices[0].message.content or "").strip()
                    if desc:
                        return {"description": desc, "provider": "groq"}
                except Exception as e:
                    last_err = str(e)
                    continue
        # 2. Fallback to OpenRouter vision - NEW
        if OPENROUTER_API_KEY:
            try:
                desc = await _describe_openrouter(prompt, f"{header},{img_data}", max_tok)
                return {"description": desc, "provider": "openrouter"}
            except Exception as e:
                last_err = f"openrouter: {e}"
        raise RuntimeError(last_err or "Vision model unavailable")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(503, f"Look for me busy: {str(e)}")
