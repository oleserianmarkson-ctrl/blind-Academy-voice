import io, os, re, hashlib, asyncio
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
MODELS = ["llama-3.1-8b-instant","llama-3.3-70b-versatile","gemma2-9b-it","mixtral-8x7b-32768"]

@app.get("/")
def home(): return {"status":"Blind Voice 254 backend running"}

class TTSRequest(BaseModel):
    text: str
    voice: str = "en-KE-AsiliaNeural"
    language: str = "en"

async def speak(text, voice):
    chunks=[text[i:i+1000] for i in range(0,len(text),1000)]
    audio=b""
    for c in chunks:
        comm=edge_tts.Communicate(c, voice, rate="+15%")
        buf=io.BytesIO()
        async for chunk in comm.stream():
            if chunk["type"]=="audio": buf.write(chunk["data"])
        audio+=buf.getvalue()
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
            text="\n".join((p.extract_text() or "") for p in reader.pages)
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
    raise HTTPException(503, f"AI busy, try again: {last_err}")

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
