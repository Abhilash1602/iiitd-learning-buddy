from fastapi import FastAPI
from app.routes.chat import router as chat_router
from app.routes.courses import router as courses_router

app = FastAPI(title="Agentic Guide Backend")

app.include_router(chat_router)
app.include_router(courses_router, prefix="/api", tags=["courses"])


@app.get("/health")
def health():
    return {"status": "ok"}