from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import os

from ai.chatbot import Chatbot

app = FastAPI(title="AI Legal Chatbot")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Initialize chatbot (will create or load vector store in data/)
chatbot = Chatbot()

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/chat")
async def chat(question: str = Form(...)):
    try:
        answer, sources = chatbot.query(question)
        return JSONResponse({"answer": answer, "sources": sources})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/api/ingest")
async def ingest():
    # Ingest files from data/ and return status
    try:
        count = chatbot.ingest_documents("data/")
        return {"status": "ok", "ingested_files": count}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
