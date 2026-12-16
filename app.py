import io, os, re, hashlib, asyncio, base64, random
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

# ===== WELCOME INTRO - ENGLISH + SWAHILI =====
def get_intro(voice, text):
    is_sw = voice.startswith("sw-")
    topic = " ".join(text.split()[:4])
    if is_sw:
        return f"Hello, karibu Blind Academy. Umepakia noti zako kuhusu {topic}. Nitakusomea, kaa nami tunaposonga pamoja. ... "
    else:
        return f"Hello, welcome to Blind Academy. You've uploaded your notes about {topic}. I'm going to read for you, so stay tuned as we move together. ... "

# ===== EXPANDED EMOTIONS - ENGLISH + SWAHILI + INCLUSIVE =====
EMOTIONS = {
    "hurt": {
        "words": ["hurt","pain","sad","death","died","loss","cry","crying","lonely","grief","mourning","funeral","sick","illness","disease","hospital","suffering","broken","heartbreak","maumivu","huzuni","kifo","kilio","ugonjwa","pole","umia","mateso","upweke"],
        "cue_en": "Take your time, ... ",
        "cue_sw": "Pole, ... chukua muda wako, ... ",
        "profile": {"rate": "-15%", "pitch": "-10Hz", "volume": "-8%"}
    },
    "love": {
        "words": ["love","loved","lover","romance","wedding","marriage","family","friend","friendship","care","kindness","upendo","mapenzi","familia","rafiki","mpendwa","penda"],
        "cue_en": "This one is emotional, ... ",
        "cue_sw": "Hii ni ya hisia, ... ",
        "profile": {"rate": "+0%", "pitch": "+2Hz", "volume": "-6%"}
    },
    "happy": {
        "words": ["happy","joy","joyful","celebrate","celebration","success","win","won","party","birthday","graduation","furaha","sherehe","ushindi","kuhitimu","siku ya kuzaliwa"],
        "cue_en": "This is a happy one, ... ",
        "cue_sw": "Hii ni ya furaha, ... ",
        "profile": {"rate": "+12%", "pitch": "+5Hz", "volume": "-2%"}
    },
    "angry": {
        "words": ["angry","anger","furious","fight","conflict","war","injustice","corruption","protest","hasibu","hasira","vita","dhuluma","rushwa","uongo"],
        "cue_en": "Listen, this one is strong, ... ",
        "cue_sw": "Sikiliza, hii ni kali, ... ",
        "profile": {"rate": "+5%", "pitch": "-5Hz", "volume": "+3%"}
    },
    "fear": {
        "words": ["fear","scared","afraid","anxiety","worry","stress","panic","danger","threat","hofia","wasiwasi","hatari","oga","huzuni"],
        "cue_en": "Breathe, ... take it slow, ... ",
        "cue_sw": "Pumua, ... pole pole, ... ",
        "profile": {"rate": "-10%", "pitch": "-5Hz", "volume": "-6%"}
    },
    "hope": {
        "words": ["hope","hopeful","faith","believe","dream","future","courage","brave","matumaini","imani","ndoto","ujasiri","tumaini"],
        "cue_en": "Hold on to hope, ... ",
        "cue_sw": "Shikilia matumaini, ... ",
        "profile": {"rate": "+5%", "pitch": "+0Hz", "volume": "-3%"}
    },
    "motivation": {
        "words": ["motivation","inspire","inspiration","discipline","hard work","never give up","achieve","goal","focus","bidii","malengo","mafanikio","motisha","hamasa"],
        "cue_en": "Listen, this will push you, ... ",
        "cue_sw": "Sikiliza, hii itakusukuma, ... ",
        "profile": {"rate": "+8%", "pitch": "+2Hz", "volume": "+2%"}
    },
    "professional": {
        "words": ["professional","business","law","contract","policy","procedure","formal","meeting","company","management","finance","marketing","kazi","sheria","biashara","kampuni","usimamizi","fedha"],
        "cue_en": "",
        "cue_sw": "",
        "profile": {"rate": "+10%", "pitch": "+0Hz", "volume": "+0%"}
    },
    "religious": {
        "words": ["god","jesus","bible","quran","prayer","church","mosque","faith","spirit","holy","mungu","yesu","biblia","quran","sala","kanisa","msikiti","roho","takatifu","maombi"],
        "cue_en": "Let us listen with respect, ... ",
        "cue_sw": "Tusikilize kwa heshima, ... ",
        "profile": {"rate": "-5%", "pitch": "-3Hz", "volume": "-5%"}
    },
    "science": {
        "words": ["photosynthesis","biology","chemistry","physics","atom","cell","energy","gravity","experiment","sayansi","biolojia","kemia","fizikia","jaribio"],
        "cue_en": "Let us think about this, ... ",
        "cue_sw": "Hebu tufikirie, ... ",
        "profile": {"rate": "+0%", "pitch": "-2Hz", "volume": "-3%"}
    },
    "history": {
        "words": ["history","ancient","colonial","independence","king","queen","empire","historia","uhuru","ukoloni","mfalme"],
        "cue_en": "Let us go back in time, ... ",
        "cue_sw": "Turudi nyuma kidogo, ... ",
        "profile": {"rate": "+2%", "pitch": "-2Hz", "volume": "-3%"}
    },
    "important": {
        "words": ["important","exam","must remember","definition","note:","crucial","key point","muhimu","mtihani","kumbuka"],
        "cue_en": "Listen carefully, ... ",
        "cue_sw": "Sikiliza vizuri, ... ",
        "profile": {"rate": "+0%", "pitch": "-5Hz", "volume": "-2%"}
    },
    "example": {
        "words": ["example","e.g.","for instance","mfano","hadithi"],
        "cue_en": "Imagine this, ... ",
        "cue_sw": "Fikiria hivi, ... ",
        "profile": {"rate": "+10%", "pitch": "+3Hz", "volume": "-3%"}
    },
    "summary": {
        "words": ["summary","conclusion","muhtasari","hitimisho"],
        "cue_en": "So, ... let us recap, ... ",
        "cue_sw": "Hebu tukumbuke, ... ",
        "profile": {"rate": "+0%", "pitch": "-2Hz", "volume": "-5%"}
    },
    "question": {
        "words": ["what","why","how","when","where","nini","kwanini","vipi","lini","wapi"],
        "cue_en": "Good question, ... ",
        "cue_sw": "Swali zuri, ... ",
        "profile": {"rate": "+8%", "pitch": "+2Hz", "volume": "-3%"}
    },
}

def get_emotion(text, voice, is_first=False):
    t = text.lower()
    is_sw = voice.startswith("sw-")
    if is_first:
        cue = "Sawa, ... tuongee kuhusu ... " if is_sw else "Okay, ... let's talk about ... "
        return cue, {"rate": "+5%", "pitch": "-2Hz", "volume": "-4%"}, voice
    for name, data in EMOTIONS.items():
        if any(k in t for k in data["words"]):
            cue = data["cue_sw"] if is_sw else data["cue_en"]
            return cue, data["profile"], voice
    # Normal - natural breathing filler sometimes
    cue = random.choice(["", "", "And, ... ", "So, ... ", "Now, ... "]) if not is_sw else random.choice(["", "", "Na, ... ", "Sasa, ... "])
    return cue, {"rate": "+8%", "pitch": "-2Hz", "volume": "-4%"}, voice

async def speak(text, voice):
    chunks = re.findall(r'[^.!?]+[.!?]+|[^.!?]+$', text)
    audio = b""
    # 1. WELCOME FIRST
    intro = get_intro(voice, text)
    comm = edge_tts.Communicate(intro, voice, rate="+5%", pitch="-2Hz", volume="-3%")
    buf = io.BytesIO()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    audio += buf.getvalue()
    # 2. READ NOTES WITH EMOTION + BREATHING
    for i, c in enumerate(chunks):
        c = c.strip()
        if not c:
            continue
        cue, p, use_voice = get_emotion(c, voice, is_first=(i==0))
        c = c.replace(",", ", ... ")
        full_text = cue + c + " ... "
        comm = edge_tts.Communicate(full_text, use_voice, rate=p["rate"], pitch=p["pitch"], volume=p["volume"])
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
