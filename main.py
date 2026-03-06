# ============================================================
# AI News Summariser — FastAPI Backend
# ============================================================
# pip install:
#   fastapi uvicorn[standard] requests beautifulsoup4
#   python-multipart nltk rake-nltk textblob
# ============================================================

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
import sqlite3, io, csv, re, datetime, requests, functools
from bs4 import BeautifulSoup

app = FastAPI(title="AI News Summariser", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Database ──────────────────────────────────────────────────
DB_PATH = "history.db"

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            action    TEXT NOT NULL,
            source    TEXT,
            snippet   TEXT,
            result    TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ── NLTK downloads ────────────────────────────────────────────
import nltk
for pkg in ["punkt", "stopwords", "punkt_tab"]:
    try:
        nltk.download(pkg, quiet=True)
    except:
        pass

# ── Logging helper ────────────────────────────────────────────
def log(action, source, snippet, result):
    try:
        conn = get_db()
        conn.execute(
            "INSERT INTO history (timestamp,action,source,snippet,result) VALUES (?,?,?,?,?)",
            (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             action, source, snippet[:200], result[:500])
        )
        conn.commit()
        conn.close()
    except:
        pass

# ============================================================
# FEATURE 1 — SUMMARISE (extractive, instant)
# ============================================================
def do_summarise(text, num_sentences=5):
    try:
        from nltk.tokenize import sent_tokenize, word_tokenize
        from nltk.corpus import stopwords
        from collections import Counter
        import string

        sentences = sent_tokenize(text)
        if len(sentences) <= num_sentences:
            return text

        stop_words = set(stopwords.words("english"))
        all_words = [
            w.lower() for w in word_tokenize(text)
            if w.lower() not in stop_words and w not in string.punctuation
        ]
        freq = Counter(all_words)

        def score(sent):
            return sum(
                freq.get(w.lower(), 0)
                for w in word_tokenize(sent)
                if w.lower() not in stop_words
            )

        scored = sorted(
            [(score(s), i, s) for i, s in enumerate(sentences)],
            reverse=True
        )[:num_sentences]
        return " ".join(s for _, _, s in sorted(scored, key=lambda x: x[1]))
    except:
        parts = re.split(r"(?<=[.!?])\s+", text)
        return " ".join(parts[:5])

# ============================================================
# FEATURE 2 — TRANSLATE TO TAMIL (Google free API)
# ============================================================
def do_translate(text):
    try:
        snippet = " ".join(text.split()[:200])
        url = "https://translate.googleapis.com/translate_a/single"
        params = {
            "client": "gtx",
            "sl": "en",
            "tl": "ta",
            "dt": "t",
            "q": snippet
        }
        resp = requests.get(
            url, params=params,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10
        )
        resp.raise_for_status()
        data = resp.json()
        return "".join(part[0] for part in data[0] if part[0])
    except:
        return "Translation unavailable. Please check your internet connection."

# ============================================================
# FEATURE 3 — SENTIMENT (TextBlob, instant)
# ============================================================
def do_sentiment(text):
    try:
        from textblob import TextBlob
        polarity = TextBlob(text[:1000]).sentiment.polarity
        if polarity > 0.1:
            return "Positive", round(0.5 + polarity / 2, 4)
        elif polarity < -0.1:
            return "Negative", round(0.5 + abs(polarity) / 2, 4)
        else:
            return "Neutral", 0.65
    except:
        pos = {"good","great","excellent","best","success","win","happy",
               "wonderful","amazing","love","perfect","hope","peace","strong"}
        neg = {"bad","terrible","worst","fail","crisis","war","problem",
               "threat","risk","danger","loss","poor","weak","attack","death"}
        words = set(text.lower().split())
        p = len(words & pos)
        n = len(words & neg)
        if p > n:
            return "Positive", round(0.6 + min(p * 0.05, 0.35), 4)
        elif n > p:
            return "Negative", round(0.6 + min(n * 0.05, 0.35), 4)
        return "Neutral", 0.65

# ============================================================
# FEATURE 4 — KEYWORDS (RAKE, instant)
# ============================================================
def do_keywords(text):
    try:
        from rake_nltk import Rake
        r = Rake()
        r.extract_keywords_from_text(text[:2000])
        phrases = r.get_ranked_phrases()[:8]
        if phrases:
            return [
                {"word": p.title(), "type": "KEYWORD", "score": round(1.0 - i * 0.1, 2)}
                for i, p in enumerate(phrases)
            ]
    except:
        pass
    # fallback frequency
    from collections import Counter
    import string
    stop = {
        "the","a","an","and","or","but","in","on","at","to","for","of","with",
        "is","was","are","were","be","been","has","have","had","will","would",
        "could","should","that","this","it","its","by","from","as","not","no",
        "they","their","we","you","he","she","said","also","after","more","all"
    }
    words = [
        w.strip(string.punctuation) for w in text.lower().split()
        if len(w.strip(string.punctuation)) > 3 and w not in stop
    ]
    common = Counter(words).most_common(8)
    if not common:
        return [{"word": "News", "type": "KEYWORD", "score": 1.0}]
    return [
        {"word": w.title(), "type": "KEYWORD", "score": round(c / common[0][1], 2)}
        for w, c in common
    ]

# ============================================================
# API ROUTES
# ============================================================

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.datetime.now().isoformat()}

class URLRequest(BaseModel):
    url: str

@app.post("/fetch-url")
def fetch_url(body: URLRequest):
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        resp = requests.get(body.url, headers=headers, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script","style","nav","footer","aside","header","noscript","iframe"]):
            tag.decompose()
        text = re.sub(
            r"\s+", " ",
            " ".join(p.get_text(" ", strip=True) for p in soup.find_all("p"))
        ).strip()
        if len(text) < 100:
            raise HTTPException(422, "Could not extract enough text from that URL.")
        log("URL Fetch", body.url, text[:80], f"{len(text.split())} words")
        return {"text": text, "words": len(text.split()), "url": body.url}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))

class TextRequest(BaseModel):
    text: str
    source: Optional[str] = "unknown"

@app.post("/summarize")
def summarize(body: TextRequest):
    if not body.text.strip():
        raise HTTPException(400, "Text is empty.")
    try:
        result = do_summarise(body.text)
        log("Summarize", body.source, body.text[:80], result)
        return {"summary": result}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/translate")
def translate(body: TextRequest):
    if not body.text.strip():
        raise HTTPException(400, "Text is empty.")
    try:
        result = do_translate(body.text)
        log("Translate Tamil", body.source, body.text[:80], result)
        return {"translation": result}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/sentiment")
def sentiment(body: TextRequest):
    if not body.text.strip():
        raise HTTPException(400, "Text is empty.")
    try:
        label, score = do_sentiment(body.text)
        log("Sentiment", body.source, body.text[:80], f"{label} ({score})")
        return {"label": label, "score": score, "raw_label": label}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/keywords")
def keywords(body: TextRequest):
    if not body.text.strip():
        raise HTTPException(400, "Text is empty.")
    try:
        tags = do_keywords(body.text)
        log("Keywords", body.source, body.text[:80], str([t["word"] for t in tags]))
        return {"keywords": tags}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.get("/history")
def get_history(limit: int = Query(50, le=200)):
    conn = get_db()
    rows = conn.execute(
        "SELECT id,timestamp,action,source,snippet FROM history ORDER BY id DESC LIMIT ?",
        (limit,)
    ).fetchall()
    conn.close()
    return {"history": [dict(r) for r in rows]}

@app.delete("/history")
def clear_history():
    conn = get_db()
    conn.execute("DELETE FROM history")
    conn.commit()
    conn.close()
    return {"message": "History cleared"}

@app.get("/export-csv")
def export_csv():
    conn = get_db()
    rows = conn.execute(
        "SELECT id,timestamp,action,source,snippet,result FROM history ORDER BY id ASC"
    ).fetchall()
    conn.close()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Timestamp", "Action", "Source", "Snippet", "Result"])
    for row in rows:
        writer.writerow(list(row))
    output.seek(0)
    filename = f"news_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
