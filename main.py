from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn, tempfile, os, json, sqlite3
from datetime import datetime

app = FastAPI(title="EmoSense AI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Database ────────────────────────────────────────────────────────────────
DB = "emosense.db"

def init_db():
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS analyses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        type TEXT, input_text TEXT, transcript TEXT,
        emotions TEXT, dominant_emotion TEXT,
        sentiment TEXT, confidence REAL, created_at TEXT
    )""")
    c.commit(); c.close()

init_db()

# ── Model loaders ───────────────────────────────────────────────────────────
_emotion_pipe = None
_whisper_model = None

def get_emotion_pipe():
    global _emotion_pipe
    if _emotion_pipe is None:
        from transformers import pipeline
        print("[EmoSense] Loading emotion model...")
        _emotion_pipe = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None, device=-1
        )
        print("[EmoSense] Emotion model ready ✓")
    return _emotion_pipe

def get_whisper():
    global _whisper_model
    if _whisper_model is None:
        import whisper
        print("[EmoSense] Loading Whisper model...")
        _whisper_model = whisper.load_model("base")
        print("[EmoSense] Whisper model ready ✓")
    return _whisper_model

# Pre-load emotion model at startup so first request is fast
import threading
threading.Thread(target=get_emotion_pipe, daemon=True).start()

# ── Constants ───────────────────────────────────────────────────────────────
EMOTION_META = {
    "joy":      {"color": "#FFD700", "emoji": "😊", "bg": "#FFF9E6"},
    "sadness":  {"color": "#4A90D9", "emoji": "😢", "bg": "#EBF4FF"},
    "anger":    {"color": "#E74C3C", "emoji": "😠", "bg": "#FDECEA"},
    "fear":     {"color": "#9B59B6", "emoji": "😨", "bg": "#F5EEF8"},
    "surprise": {"color": "#F39C12", "emoji": "😲", "bg": "#FEF9E7"},
    "disgust":  {"color": "#27AE60", "emoji": "🤢", "bg": "#EAFAF1"},
    "neutral":  {"color": "#95A5A6", "emoji": "😐", "bg": "#F2F3F4"},
}

# ── Helpers ─────────────────────────────────────────────────────────────────
def run_emotion(text: str):
    pipe = get_emotion_pipe()
    raw = pipe(text[:512])[0]
    emotions = sorted(
        [{"label": r["label"], "score": round(r["score"] * 100, 2),
          **EMOTION_META.get(r["label"], {"color": "#888", "emoji": "❓", "bg": "#eee"})}
         for r in raw],
        key=lambda x: x["score"], reverse=True
    )
    dominant = emotions[0]["label"]
    sentiment = (
        "positive" if dominant in ["joy", "surprise"] else
        "negative" if dominant in ["anger", "sadness", "fear", "disgust"] else
        "neutral"
    )
    return emotions, dominant, sentiment, emotions[0]["score"]

def sentence_heatmap(text: str):
    sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    sentences = sentences[:20]
    if not sentences:
        return []
    pipe = get_emotion_pipe()
    # Batch all sentences in ONE model call — much faster than looping
    batch_results = pipe([s[:512] for s in sentences])
    result = []
    for s, raw in zip(sentences, batch_results):
        top = max(raw, key=lambda x: x["score"])
        meta = EMOTION_META.get(top["label"], {"color": "#888", "emoji": "❓", "bg": "#eee"})
        result.append({"text": s, "emotion": top["label"], "score": round(top["score"] * 100, 2), **meta})
    return result

def save(type_, input_text, transcript, emotions, dominant, sentiment, confidence):
    c = sqlite3.connect(DB)
    c.execute(
        "INSERT INTO analyses VALUES (NULL,?,?,?,?,?,?,?,?)",
        (type_, input_text, transcript, json.dumps(emotions), dominant, sentiment, confidence, datetime.utcnow().isoformat())
    )
    c.commit(); c.close()

# ── Routes ───────────────────────────────────────────────────────────────────
class TextReq(BaseModel):
    text: str

@app.get("/")
def root():
    return {"status": "EmoSense AI running 🚀"}

@app.post("/analyze/text")
async def analyze_text(req: TextReq):
    if not req.text.strip():
        raise HTTPException(400, "Text cannot be empty")
    emotions, dominant, sentiment, confidence = run_emotion(req.text)
    heatmap = sentence_heatmap(req.text)
    save("text", req.text, None, emotions, dominant, sentiment, confidence)
    return {"emotions": emotions, "dominant_emotion": dominant, "sentiment": sentiment,
            "confidence": confidence, "heatmap": heatmap}

@app.post("/analyze/speech")
async def analyze_speech(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in (".wav", ".mp3", ".m4a", ".ogg", ".webm"):
        raise HTTPException(400, "Unsupported audio format")
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        model = get_whisper()
        result = model.transcribe(tmp_path)
        transcript = result["text"].strip()
        language = result.get("language", "en")
        if not transcript:
            raise HTTPException(400, "Could not transcribe audio")
        emotions, dominant, sentiment, confidence = run_emotion(transcript)
        heatmap = sentence_heatmap(transcript)
        save("speech", None, transcript, emotions, dominant, sentiment, confidence)
        return {"transcript": transcript, "language": language, "emotions": emotions,
                "dominant_emotion": dominant, "sentiment": sentiment,
                "confidence": confidence, "heatmap": heatmap}
    finally:
        os.unlink(tmp_path)

@app.get("/history")
def get_history(limit: int = 20):
    c = sqlite3.connect(DB)
    rows = c.execute(
        "SELECT id,type,input_text,transcript,dominant_emotion,sentiment,confidence,created_at FROM analyses ORDER BY id DESC LIMIT ?",
        (limit,)
    ).fetchall()
    c.close()
    return [{"id": r[0], "type": r[1], "text": (r[2] or r[3] or "")[:120],
             "dominant_emotion": r[4], "sentiment": r[5],
             "confidence": r[6], "created_at": r[7]} for r in rows]

@app.delete("/history/{item_id}")
def delete_history(item_id: int):
    c = sqlite3.connect(DB)
    c.execute("DELETE FROM analyses WHERE id=?", (item_id,))
    c.commit(); c.close()
    return {"message": "Deleted"}

@app.get("/stats")
def get_stats():
    c = sqlite3.connect(DB)
    total = c.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
    by_emotion = c.execute("SELECT dominant_emotion,COUNT(*) FROM analyses GROUP BY dominant_emotion").fetchall()
    by_sentiment = c.execute("SELECT sentiment,COUNT(*) FROM analyses GROUP BY sentiment").fetchall()
    c.close()
    return {
        "total": total,
        "by_emotion": [{"emotion": r[0], "count": r[1]} for r in by_emotion],
        "by_sentiment": [{"sentiment": r[0], "count": r[1]} for r in by_sentiment],
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
