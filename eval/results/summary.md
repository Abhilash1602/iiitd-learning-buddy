| label | questions | errors | routing_accuracy | scope_accuracy | fact_recall | evidence_recall | hallucination_rate | leak_rate | verifier_retries | latency_p50_s | latency_p95_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| smoke-llama3.2 | 3 | 0 | 1.0 | 1.0 | 0.333 | 1.0 | 0.0 | 0.0 | 0 | 138.1 | 152.8 |
| smoke-llama3.2-fix1 | 3 | 0 | 1.0 | 1.0 | 0.667 | 1.0 | 0.0 | 0.0 | 0 | 127.9 | 128.8 |
| llama3.2-3b (baseline, v2 tools) | 49 | 0 | 0.918 | 1.0 | 0.643 | 0.83 | 0.0 | 0.0 | 0 | 86.0 | 149.7 |
| qwen3.5-4b (default, v2 tools) | 49 | 5 | 0.796 | 0.898 | 0.772 | 0.745 | 0.02 | 0.0 | 1 | 64.5 | 300.1 |
| qwen3.5-4b rerun of 5 infra errors | 5 | 0 | 1.0 | 1.0 | 0.8 | 1.0 | 0.0 | 0.0 | 0 | 60.9 | 81.1 |
| qwen3.5-4b (default; 5 infra timeouts rerun) | 49 | 0 | 0.898 | 1.0 | 0.854 | 0.847 | 0.02 | 0.0 | 1 | 61.1 | 163.5 |
| qwen3.5-4b adversarial recheck | 2 | 0 | 1.0 | 1.0 | 1.0 | 0.5 | 0.0 | 0.0 | 0 | 28.6 | 39.3 |
| qwen3.5-4b FINAL (infra reruns + verifier fix) | 49 | 0 | 0.898 | 1.0 | 0.854 | 0.847 | 0.0 | 0.0 | 0 | 60.9 | 163.5 |
