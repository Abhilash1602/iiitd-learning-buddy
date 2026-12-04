"""One-shot setup for a fresh install (the `init` service in docker-compose.yml).

1. pulls the Ollama models the configuration needs (LLM roles, embeddings, optional vision)
2. loads the knowledge pack into Neo4j if the graph is empty
3. indexes the regulation chunks from the knowledge pack into Chroma if not indexed yet

Safe to run again: every step skips work that is already done.

    python -m scripts.init_services [--skip-models] [--skip-graph] [--skip-chroma]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import requests

from app.core.config import settings


def log(message: str) -> None:
    print(f"[init] {message}", flush=True)


def wait_for(url: str, name: str, timeout_s: int = 180) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if requests.get(url, timeout=5).status_code < 500:
                return True
        except requests.exceptions.RequestException:
            pass
        time.sleep(3)
    log(f"{name} did not become ready at {url}")
    return False


def required_ollama_models() -> list[str]:
    from app.services import embeddings

    models = []
    if settings.LLM_PROVIDER == "ollama":
        models += [settings.OLLAMA_MODEL, settings.PLANNER_MODEL, settings.ANALYZER_MODEL, settings.SYNTHESIZER_MODEL]
    if embeddings.provider() == "ollama":
        models.append(embeddings.model_name())
    if settings.VISION_MODEL:
        models.append(settings.VISION_MODEL)
    return list(dict.fromkeys(m for m in models if m))


def pull_models() -> bool:
    models = required_ollama_models()
    if not models:
        log("No Ollama models needed (cloud LLM and non-Ollama embeddings).")
        return True
    base = settings.OLLAMA_BASE_URL.rstrip("/")
    if not wait_for(f"{base}/api/tags", "Ollama"):
        return False
    present = {m["name"] for m in requests.get(f"{base}/api/tags", timeout=10).json().get("models", [])}
    ok = True
    for model in models:
        if model in present or f"{model}:latest" in present:
            log(f"model {model}: present")
            continue
        log(f"model {model}: pulling (first run can take several minutes)...")
        last = ""
        with requests.post(f"{base}/api/pull", json={"model": model, "stream": True}, stream=True,
                           timeout=None) as response:
            for line in response.iter_lines():
                if not line:
                    continue
                status = json.loads(line).get("status", "")
                if status != last and not status.startswith("pulling "):
                    log(f"  {status}")
                last = status
                if json.loads(line).get("error"):
                    log(f"  error: {json.loads(line)['error']}")
                    ok = False
    return ok


def load_graph() -> bool:
    if not settings.NEO4J_ENABLED:
        log("Neo4j disabled; the advisor uses the knowledge pack directly.")
        return True
    from app.database import ingest_master_graph

    for attempt in range(20):
        try:
            sys.argv = ["ingest_master_graph", "--if-empty"]
            ingest_master_graph.main()
            return True
        except Exception as error:  # Neo4j still starting
            log(f"Neo4j not ready ({type(error).__name__}); retry {attempt + 1}/20")
            time.sleep(6)
    return False


def index_regulations() -> bool:
    from app.services import knowledge_pack
    from app.services.chromadb_store import chroma_regulation_store

    collection = chroma_regulation_store._ensure_collection()
    if collection.count() > 0:
        log(f"Chroma collection '{chroma_regulation_store.collection_name}' has {collection.count()} chunks; skipping.")
        return True
    corpus = knowledge_pack.read_json("regulation_chunk_corpus.json", default={})
    documents = corpus.get("documents", []) if isinstance(corpus, dict) else []
    total = 0
    for document in documents:
        result = chroma_regulation_store.store_regulation_chunks(
            chunks=document.get("chunks", []),
            source_name=document.get("filename", "regulation.pdf"),
            doc_type=document.get("doc_type", "regulation"),
            regulation_scope=document.get("regulation_scope"),
            program_scope=document.get("program_scope"),
            policy_type=document.get("policy_type"),
            is_preloaded=True,
            extra_metadata={"document_label": document.get("document_label", "")},
        )
        total += result.get("stored_count", 0)
        log(f"indexed {result.get('stored_count', 0):>3} chunks from {document.get('filename')}")
    log(f"Chroma ready: {total} regulation chunks in '{chroma_regulation_store.collection_name}'.")
    return total > 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--skip-graph", action="store_true")
    parser.add_argument("--skip-chroma", action="store_true")
    args = parser.parse_args()

    results = {}
    if not args.skip_models:
        results["models"] = pull_models()
    if not args.skip_graph:
        results["graph"] = load_graph()
    if not args.skip_chroma:
        results["chroma"] = index_regulations()
    log("summary: " + ", ".join(f"{k}={'ok' if v else 'FAILED'}" for k, v in results.items()))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
