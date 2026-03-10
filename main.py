"""
main.py  —  TAN45 Tech Agentic Chatbot  |  FastAPI Server
"""
from fastapi.responses import StreamingResponse
from fastapi import FastAPI, HTTPException,Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from fastapi.responses import StreamingResponse
import json

from workflow import run_workflow

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="TAN45 Tech AI Assistant",
    description="Combines company RAG and live web search to answer queries.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static folder
app.mount("/static", StaticFiles(directory="static"), name="static")

# Setup templates
templates = Jinja2Templates(directory="templates")

# ── Schemas ───────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    query: str

    model_config = {
        "json_schema_extra": {
            "example": {"query": "What services does TAN45 Tech offer?"}
        }
    }


class ChatResponse(BaseModel):
    query: str
    answer: str


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

def stream_generator(query: str):
    for token in run_workflow(query):
        yield token
        
@app.post("/chat", tags=["Chat"])
def chat(request: ChatRequest):

    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    return StreamingResponse(
        stream_generator(request.query),
        media_type="text/plain"
    )


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
