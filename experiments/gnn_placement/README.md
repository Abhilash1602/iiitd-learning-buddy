# Experiment: GNN placement prediction (retired)

This was the first attempt at predicting placement from grades: a heterogeneous GraphSAGE
model (`train_gcn.py`) over a graph exported from Neo4j (`extract_graph_to_pyg.py`), trained
as link prediction on `(student)-[:placed_at]->(company)`. It never beat chance (AUC about 0.5).
It is kept here as a documented negative result; nothing in `app/` uses it.

## Why it failed

| Problem | Effect |
|---|---|
| Only 55 `placed_at` edges survived name matching (of 152 placement rows) | 10% val/test splits held about 5 positives each; AUC on 10 samples is noise |
| Company nodes had a constant feature `[1.0]` | Companies were distinguishable only through sparse structure |
| The task was "which company", not "placed or not" | Unplaced students were never modelled; random negatives were often plausible pairs |
| Student features (CPI, SPI, 10th, 12th) were unscaled and 10th/12th were 93% zeros | The encoder had almost no signal |
| One batch, about 144 students | Far too few graphs-worth of signal for a learned model |

## What replaced it

`scripts/build_knowledge_pack.py::build_trajectory_stats` computes placement rate and role
mix per CGPA band (and pooled either side of a 7.5 split) with Jeffreys credible intervals,
from the 144 students with a CGPA matched to their batch's offers. Groups under 10 students
are merged, rates are rounded and clipped to 10-90%, and role or course cells under k=5 are
suppressed. `app/services/trajectory.py` turns these aggregates into the decision tree the UI
shows, with the student's own fit (skills, courses, answers) displayed beside the historical
rates instead of mixed into them.

The lesson for the talk: with one batch of data, a calibrated, explainable aggregate beats a
graph neural network, and it is the only version that can ship without leaking records.

Running the old code needs `requirements-ml.txt` (torch, torch_geometric) and a populated
Neo4j graph that includes student nodes, which the current ingest no longer creates.
