# AI News Intelligence Hub — Full Stack

## Project Structure
```
news-hub/
├── backend/
│   ├── main.py           ← FastAPI server
│   └── requirements.txt  ← Python dependencies
└── frontend/
    └── index.html        ← Web UI (open in browser)
```

## Quick Start

### 1. Install Python Dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 2. Start the Backend
```bash
cd backend
python main.py
# OR:
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
Backend runs at: http://localhost:8000
API docs at:     http://localhost:8000/docs

### 3. Open the Frontend
Just open `frontend/index.html` in your browser.
No build step needed.

## API Endpoints

| Method | Endpoint       | Description                        |
|--------|----------------|------------------------------------|
| GET    | /health        | Backend health check               |
| POST   | /fetch-url     | Fetch & extract text from URL      |
| POST   | /summarize     | Summarize article (BART-large-CNN) |
| POST   | /translate     | Translate to Tamil (NLLB-200)      |
| POST   | /sentiment     | Sentiment analysis (RoBERTa)       |
| POST   | /keywords      | NER keyword extraction (BERT)      |
| GET    | /history       | Get session history from SQLite    |
| DELETE | /history       | Clear history                      |
| GET    | /export-csv    | Download history as CSV            |

## Models Used (auto-downloaded from HuggingFace on first use)
- **Summarizer**: facebook/bart-large-cnn
- **Translator**:  facebook/nllb-200-distilled-600M
- **Sentiment**:   cardiffnlp/twitter-roberta-base-sentiment-latest
- **NER**:         dslim/bert-base-NER

## Notes
- Models download automatically on first use (~3–5 GB total)
- All inference runs locally on CPU (no API keys needed)
- History is stored in `backend/history.db` (SQLite)
- Frontend auto-pings backend every 30s and shows online/offline status
