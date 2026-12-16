import io, os, re, hashlib, asyncio, base64
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
import edge_tts
from groq import Groq
from PyPDF2 import PdfReader
import docx

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
CACHE = {}
MODELS = ["openai/gpt-oss-20b","llama-3.1-8b-instant","llama-3.3-70b-versatile","gemma2-9b-it"]
VISION_MODEL = "llama-3.2-11b-vision-preview"

@app.get("/")
def home(): return {"status":"Blind Voice 254 backend running"}

class TTSRequest(BaseModel):
    text: str
    voice: str = "en-KE-AsiliaNeural"
    language: str = "en"

# ===== HUMAN TONE + SOFT + PAUSING - WORKS FOR ALL 8 VOICES =====
def get_tone_and_cue(text, voice):
    t = text.lower()
    is_sw = voice.startswith("sw-")

    # IMPORTANT - soft, slow, firm, with pause
    if any(k in t for k in ["important", "exam", "must remember", "definition", "note:", "muhimu", "mtihani"]):
        cue = "Sikiliza vizuri, ... " if is_sw else "Listen carefully, ... "
        profile = {"rate": "+0%", "pitch": "-5Hz", "volume": "-2%"}
        return cue, profile

    # EXAMPLE - warm, a bit lighter, with pause
    if any(k in t for k in ["example", "e.g.", "for instance", "mfano"]):
        cue = "Fikiria hivi, ... " if is_sw else "Imagine this, ... "
        profile = {"rate": "+10%", "pitch": "+3Hz", "volume": "-3%"}
        return cue, profile

    # SUMMARY - gentle, slow, soft
    if any(k in t for k in ["summary", "conclusion", "muhtasari", "hitimisho"]):
        cue = "Hebu tukumbuke, ... " if is_sw else "Now, let us recap, ... "
        profile = {"rate": "+0%", "pitch": "-2Hz", "volume": "-5%"}
        return cue, profile

    # NORMAL - soft, natural, not fast
    return "", {"rate": "+8%", "pitch": "-2Hz", "volume": "-4%"}

async def speak(text, voice):
    # Split by sentence, so tone changes per sentence and never cuts mid-sentence
    chunks = re.findall(r'[^.!?]+[.!?]+|[^.!?]+$', text)
    audio = b""
    for c in chunks:
        c = c.strip()
        if not c:
            continue
        cue, p = get_tone_and_cue(c, voice)
        # "..." = human pause / breath in Edge TTS
        full_text = cue + c + " ... "
        comm = edge_tts.Communicate(
            full_text, voice,
            rate=p["rate"],
            pitch=p["pitch"],
            volume=p["volume"]
        )
        buf = io.BytesIO()
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        audio += buf.getvalue()
    return audio

@app.get("/tts")
async def tts_get(text: str, voice: str="en-KE-AsiliaNeural", language: str="en"):
    try:
        audio=await speak(text, voice)
        return Response(content=audio, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/tts")
async def tts_post(req: TTSRequest):
    try:
        audio=await speak(req.text, req.voice)
        return Response(content=audio, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/tts-first")
async def tts_first(req: TTSRequest):
    try:
        clean=re.sub(r'\s+',' ',req.text).strip()
        parts=re.findall(r'[^.!?]+[.!?]+',clean) or [clean]
        first=' '.join(parts[:4])
        audio=await speak(first, req.voice)
        return Response(content=audio, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    try:
        data=await file.read()
        name=file.filename.lower()
        if name.endswith(".pdf"):
            reader=PdfReader(io.BytesIO(data))
            text=""
            for i,p in enumerate(reader.pages, start=1):
                text+=f"\nPage {i}\n" + (p.extract_text() or "") + "\n"
        elif name.endswith(".docx"):
            doc=docx.Document(io.BytesIO(data))
            text="\n".join(p.text for p in doc.paragraphs)
        else:
            text=data.decode("utf-8",errors="ignore")
        return {"text":text,"filename":file.filename}
    except Exception as e:
        raise HTTPException(400,str(e))

class AskRequest(BaseModel):
    question: str
    context: str = ""
    voice: str = "en-KE-AsiliaNeural"
    language: str = "en"

@app.post("/ask")
async def ask(req: AskRequest):
    is_sw = req.language=="sw" or req.voice.startswith("sw-")
    key=hashlib.sha256((req.question+"|"+req.context[:500]+"|"+("sw" if is_sw else "en")).encode()).hexdigest()
    if key in CACHE: return {"answer":CACHE[key],"cached":True}
    if is_sw:
        system="Wewe ni mwalimu msaada kwa wanafunzi wasioona Kenya. Jibu kwa Kiswahili rahisi kinachotiririka katika sentensi za kawaida zilizotenganishwa kwa koma na nukta. USITUMIE maneno kama 'kwanza, pili, tatu', USITUMIE nambari, USITUMIE bullet points. Andika kama hadithi fupi ya sentensi 2-4."
    else:
        system="You are a helpful teacher for blind students in Kenya. Answer in simple flowing English sentences separated by commas and full stops. Do NOT say 'first point, second point, third point'. Do NOT use numbering or bullet points. Write like a short paragraph of 2-4 natural sentences."
    prompt=f"Context:\n{req.context[:800]}\n\nQuestion: {req.question}\n\nAnswer briefly in flowing sentences:"
    last_err=None
    for model in MODELS:
        try:
            comp=await asyncio.to_thread(client.chat.completions.create, model=model, messages=[{"role":"system","content":system},{"role":"user","content":prompt}], temperature=0.3, max_tokens=180)
            ans=comp.choices[0].message.content.strip()
            CACHE[key]=ans
            return {"answer":ans,"cached":False}
        except Exception as e:
            last_err=str(e); continue
    raise HTTPException(503, f"AI busy: {last_err}")

EN_G1={'a':'a','b':'b','c':'c','d':'d','e':'e','f':'f','g':'g','h':'h','i':'i','j':'j','k':'k','l':'l','m':'m','n':'n','o':'o','p':'p','q':'q','r':'r','s':'s','t':'t','u':'u','v':'v','w':'w','x':'x','y':'y','z':'z','1':'a','2':'b','3':'c','4':'d','5':'e','6':'f','7':'g','8':'h','9':'i','0':'j',' ':' ','.':',',',':',','?':'?',"'":"'","-":"-"}
EN_G2=dict(EN_G1)
EN_G2.update({'and':'&','for':'(','of':'<','the':'!','with':')','ch':'CH','sh':'SH','th':'TH','wh':'WH','ed':'ED','er':'ER','ou':'OU','ow':'OW','ing':'ING','st':'ST','ar':'AR','en':'EN','in':'IN','ing':'ING'})
SW_G1={'a':'a','b':'b','c':'c','d':'d','e':'e','f':'f','g':'g','h':'h','i':'i','j':'j','k':'k','l':'l','m':'m','n':'n','o':'o','p':'p','q':'q','r':'r','s':'s','t':'t','u':'u','v':'v','w':'w','x':'x','y':'y','z':'z','ch':'ch','sh':'sh','ny':'ny','ng':'ng','1':'a','2':'b','3':'c','4':'d','5':'e','6':'f','7':'g','8':'h','9':'i','0':'j',' ':' ','.':',',',':',','?':'?',"'":"'","-":"-"}

class BRFRequest(BaseModel):
    text: str
    width: int = 40
    grade: int = 2
    language: str = "en"

def to_brf_text(text, width, grade, language):
    lines=[]; cur=""
    words=text.split()
    if language=="sw":
        table=SW_G1; grade_used=1
        for w in words:
            ww=w.lower()
            out=""; i=0
            while i<len(ww):
                found=None
                for k in sorted(table.keys(),key=len,reverse=True):
                    if ww.startswith(k,i): found=k; break
                if found: out+=table[found]; i+=len(found)
                else: i+=1
            if len(cur)+len(out)+1>width:
                if cur: lines.append(cur)
                cur=out
            else:
                cur=(cur+" "+out).strip()
    else:
        grade_used=grade
        table=EN_G2 if grade==2 else EN_G1
        for w in words:
            ww=w.lower()
            out=""; i=0
            while i<len(ww):
                found=None
                for k in sorted(table.keys(),key=len,reverse=True):
                    if ww.startswith(k,i): found=k; break
                if found: out+=table[found]; i+=len(found)
                else: i+=1
            if len(cur)+len(out)+1>width:
                if cur: lines.append(cur)
                cur=out
            else:
                cur=(cur+" "+out).strip()
    if cur: lines.append(cur)
    return "\n".join(lines), grade_used

@app.post("/brf")
def brf(req: BRFRequest):
    brf_text, grade_used = to_brf_text(req.text, req.width, req.grade, req.language)
    return {"brf":brf_text,"grade_used":grade_used,"language":req.language,"width":req.width}

class DescribeRequest(BaseModel):
    image: str
    mode: str = "short"
    language: str = "en"

@app.post("/describe")
async def describe(req: DescribeRequest):
    try:
        img_data = req.image
        if "," in img_data:
            header, img_data = img_data.split(",", 1)
        else:
            header = "data:image/jpeg;base64,"
        try:
            base64.b64decode(img_data[:100])
        except Exception:
            raise HTTPException(400, "Invalid image data")
        is_sw = req.language == "sw"
        if req.mode == "short":
            prompt = "Wewe ni macho ya mwanafunzi asiyeona. Angalia picha. Jibu Kiswahili kifupi sana, maneno 8 au chini. Mfano: Kitabu. Biolojia. Ukurasa 12." if is_sw else "You are eyes for a blind student. Look at image. Answer VERY SHORT, max 8 words. Example: Book. Biology. Page 12."
            max_tok = 50
        else:
            prompt = "Wewe ni macho ya mwanafunzi asiyeona. Eleza picha kwa Kiswahili rahisi kinachotiririka. Sema kilicho mbele, soma maandishi neno kwa neno, na vitu muhimu. Sentensi fupi wazi." if is_sw else "You are eyes for a blind student. Describe image in simple flowing English. Say what is in front, read any text word by word, mention important objects. Short clear sentences."
            max_tok = 400
        def call_vision():
            return client.chat.completions.create(
                model=VISION_MODEL,
                messages=[{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": f"{header},{img_data}"}}]}],
                temperature=0.2,
                max_tokens=max_tok
            )
        comp = await asyncio.to_thread(call_vision)
        description = comp.choices[0].message.content.strip()
        return {"description": description}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(503, f"Look for me busy: {str(e)}")
