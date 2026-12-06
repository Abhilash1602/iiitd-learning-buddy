# One image for the backend, the UI and the one-shot init job.
# Contains code + the knowledge pack; no student-level data (see .dockerignore). On a
# maintainer's machine knowledge_pack/private/ (real aggregates) is copied too: keep that
# image local. Builds from a public clone get only the synthetic knowledge_pack/sample/.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# tesseract: OCR fallback for scanned transcripts/resumes
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY scripts ./scripts
COPY knowledge_pack ./knowledge_pack
COPY eval ./eval
COPY .streamlit ./.streamlit

RUN useradd --create-home --uid 1000 advisor \
    && mkdir -p /data/chroma /data/sessions \
    && chown -R advisor:advisor /data
USER advisor

ENV KNOWLEDGE_PACK_DIR=/app/knowledge_pack \
    CHROMA_DIR=/data/chroma \
    SESSION_DB_PATH=/data/sessions/session_memory.db

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=8).status == 200 else 1)"
CMD ["uvicorn", "app.routes.main:app", "--host", "0.0.0.0", "--port", "8000"]
