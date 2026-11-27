# Resume bullets (every number is from an `evaluate_*` command in this repo)

**ChefVision: end-to-end AI cooking assistant** (Django, PostgreSQL + pgvector, HTMX, Postgres job queue, PyTorch)

- Built a full-stack app that turns photos, camera frames or video of ingredients into ranked recipes, AI-written
  recipes and diffusion-generated dish images, with a user-correction step after detection. All models run locally
  at zero API cost.
- Designed a hybrid recipe ranker (ingredient overlap + MiniLM embeddings in pgvector): Recall@1 0.87 and MRR 0.92 over
  5,000 recipes with a wrong ingredient injected into every pantry, against 0.30 / 0.48 for naive coverage. Cut query
  latency about 5x (700 to 136 ms) by fetching only needed columns, with results verified identical.
- Wrote a validation layer around a local Qwen2.5-7B (Ollama, schema-constrained JSON) that checks pantry use, diet
  and time limits and retries once: 95% valid first try, 100% after retry across 20 pantries.
- Evaluated an open-vocabulary detector (OWLv2) on 68 self-labelled photos (best F1 about 0.21) and quantified its
  ceiling: 53% of labelled ingredients were outside its vocabulary. This is why the UI keeps the user in the loop.
- Served SDXL-Turbo through an Postgres-backed job queue (SKIP LOCKED) with a remote GPU worker with HTMX polling and failure recovery; CLIP alignment matched
  12 of 12 pictures to their recipes (chance 8%). Diagnosed a 6 GB-VRAM slowdown with nvidia-smi and added memory
  offloading, cutting image time from 33 s to about 4 s warm (5.5 s mean).

Keep the bullets honest: an interviewer who runs the benchmarks should get the same numbers.
