from fastapi import FastAPI
from app.routes.chat import router as chat_router

app = FastAPI(title="Agentic Guide Backend")

app.include_router(chat_router)


@app.get("/health")
def health():
    return {"status": "ok"}