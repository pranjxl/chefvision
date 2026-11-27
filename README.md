# ChefVision

An end-to-end AI cooking assistant: recognize ingredients from a photo, let the user correct the list,
recommend recipes (stored + AI-generated), and generate a picture of the finished dish with a diffusion model.

**Stack:** Django, DRF, HTMX, PostgreSQL + pgvector, a Postgres-backed job queue, local models (OWLv2, Ollama, SDXL-Turbo) on any GPU you own.

## Quick start (everything on your computer)

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # then edit values
docker compose up -d            # Postgres with pgvector
python manage.py migrate
python manage.py runserver
```

With the default `JOB_MODE=inline`, photo reading, recipe writing and dish drawing run inside the web process, so
`runserver` is the only command you need (plus `ollama serve` for recipes). Open <http://localhost:8000/health/>:
expect `"status": "ok"`.

## Putting it online

The public site runs on free hosting (Render + Neon) and a GPU worker you start yourself (your laptop or a free
Colab/Kaggle GPU) does the AI work through a job queue in the database. When the worker is off, browsing and typed
search still work and the cook page says the AI kitchen is offline. Full steps: [docs/DEPLOY.md](docs/DEPLOY.md).

```powershell
python manage.py run_worker          # on the GPU machine, with DATABASE_URL pointing at the public database
```

## Project layout

```
config/      Django project (settings, urls)
core/        Models, importer, matching + ranking, embeddings, views, tests
core/detection/   Ingredient detectors (OWLv2, hosted vision LLM, fake), vocabulary, image safety, metrics
static/js/   capture.js (camera + video frames) and a vendored copy of htmx
templates/   Base layout, recipe pages, "Cook with my ingredients" flow
```

## Recipe data (Phase 1)

Download `RAW_recipes.csv` from the Food.com Recipes and Interactions dataset on Kaggle into `data/`
(git-ignored), then:

```bash
python manage.py migrate
python manage.py import_recipes --limit 500 --reset
python manage.py test core
```

The importer drops low-quality rows (absurd durations, malformed fields), normalizes ingredient names into
an `Ingredient` table, derives `diet` (veg / egg / nonveg), protein in grams and high-protein / snack flags,
and samples with quotas so every discovery filter has results. Browse at <http://localhost:8000/recipes/>.

## Ingredient matching and retrieval (Phase 2)

Install the ML dependency once (if you have an NVIDIA GPU, install a CUDA build of torch first):

```bash
pip install -r requirements-ml.txt
python manage.py migrate                 # adds the pgvector HNSW index
python manage.py embed_recipes           # ~90 MB model download on first run
python manage.py evaluate_matching --markdown docs/eval.md
```

Try it at <http://localhost:8000/cook/> or through the API:

```bash
curl -X POST localhost:8000/api/match/ -H "Content-Type: application/json" \
     -d '{"ingredients": ["chicken", "tomato", "rice"], "diet": "nonveg", "limit": 5}'
```

How ranking works. Hard filters (diet, time, snack, high-protein) are applied first. Each remaining
recipe that shares an ingredient with the user's pantry is then scored from four signals:

| Signal | Meaning | Default weight |
|---|---|---|
| Coverage | share of the recipe's ingredients you have ("can I make it?") | 0.45 |
| Usage | share of *your* ingredients the recipe uses ("does it use what I have?") | 0.20 |
| Semantic similarity | cosine similarity of MiniLM embeddings (pgvector) | 0.20 |
| Missing penalty | penalty for each ingredient you lack, saturating at 8 | 0.15 |

Matching is word-based and ignores descriptors ("fresh", "chopped"); "chicken" earns partial credit
against "chicken breast". Salt, oil, water, sugar and flour are assumed available unless turned off.
Weights live in `RANKING_WEIGHTS` in `config/settings.py`. If the embedding model is unavailable the
app falls back to overlap-only ranking instead of failing.

`evaluate_matching` is a self-retrieval benchmark: reveal 60% of a stored recipe's ingredients and check
whether the ranker finds that recipe. It compares naive coverage, overlap, semantic-only and hybrid
ranking. It is a proxy metric, not human judgement. Tests use a built-in `hash` stand-in embedder
(`EMBEDDER_BACKEND=hash`) so they run offline; its numbers are not meaningful.

## Ingredient recognition (Phase 3)

The "Cook with my ingredients" page takes photos, a camera snapshot, a short video or typed text. It lists
what it found, lets the user tick, untick and add ingredients and set preferences, then shows about four
recipes (with a "show more" step). Video frames are sampled in the browser, so the server only ever sees images.
Photos are processed in memory and never saved.

```bash
pip install -r requirements-ml.txt            # torch + transformers come with this
python manage.py detect_image path\to\photo.jpg    # first run downloads OWLv2 (about 600 MB)
python manage.py runserver                    # then open /cook/
```

Detection backends (`DETECTOR_BACKEND` in `.env`):

| Backend | What it is | Notes |
|---|---|---|
| `owlv2` (default) | Local open-vocabulary detector (Google OWLv2) queried with `core/detection/vocabulary.py` | Runs on your GPU, photos stay on your machine. Only recognises vocabulary items. |
| `vlm` | Hosted Claude vision model | `pip install -r requirements-vlm.txt` and set `ANTHROPIC_API_KEY`. Not vocabulary-limited, but photos go to a third-party API. |
| `fake` | Canned results | For UI work and tests, no model needed. |

Score thresholds for OWLv2 (`DETECTION_THRESHOLD` shows, `DETECTION_LIKELY` pre-ticks) are starting points.
Choose them with the benchmark below rather than by feel.

### Measuring it

```bash
python manage.py check_vocabulary                      # does the detector vocabulary cover your recipes?
python manage.py evaluate_detection --init             # in data/eval_photos/: creates labels.json
#   put ~50 of your own photos in data/eval_photos/, fill in labels.json, then:
python manage.py evaluate_detection --backend owlv2 vlm --markdown docs/detection.md
python manage.py import_recipes --limit 5000 --reset && python manage.py embed_recipes
python manage.py evaluate_matching --n 100 --wrong 1 --seed 99 --markdown docs/eval-noisy.md
```

`evaluate_detection` reports precision, recall and F1 at a sweep of thresholds, so you can pick the operating
point and compare backends. `evaluate_matching --wrong 1` adds a wrong (but common) ingredient to every pantry,
which is what a detector mistake looks like to the ranker. Tune ranking weights on one `--seed` and report on another.

Known limits: a photo shows what is visible, not quantities, freshness, spices or what is inside jars, so the
review step always lets the user add items. Recipes are ranked in Python after an ingredient pre-filter, which is
comfortable at a few thousand recipes; a much larger corpus would need a smarter candidate query.

## AI recipe generation (Phase 4)

On the "Cook with my ingredients" page, the "Want something new?" button writes a new recipe from your pantry
with a local language model served by [Ollama](https://ollama.com). It is free, runs on your GPU and sends nothing
to a third party. Generated recipes are saved with `source = generated`, shown with an "AI-generated" label and a
safety notice, and never mixed into the stored-recipe search.

```bash
# one-time setup: install Ollama from ollama.com, then
ollama pull qwen2.5:7b-instruct          # about 4.7 GB, fits an RTX 3060
python manage.py generate_recipe "chicken, tomato, rice" --diet nonveg
```

The model is asked for JSON that matches a schema (Ollama structured output), then every reply is checked in code
before it is saved: at least half of the non-staple ingredients must come from the pantry, at most 3 extras, diet and
time limits respected, sensible step and ingredient counts. A failed check triggers one retry that shows the model what
was wrong. If it still fails the user sees a plain error, not a bad recipe.

```bash
python manage.py evaluate_generation --n 20 --markdown docs/generation.md   # valid-first-try %, valid-after-retry %, pantry use, seconds
```

Settings: `LLM_BACKEND` (`ollama` or `fake` for UI work), `OLLAMA_URL`, `OLLAMA_MODEL`, `OLLAMA_TIMEOUT`.
Generation runs as a queued job (the first call also loads the model, so it can take a minute). A language model can still write a recipe that is bland or wrong, which is why the page says
it has not been tested by a cook.

## Dish images (Phase 5)

Every AI-generated recipe gets a picture of the finished dish, drawn by a local diffusion model
(SDXL-Turbo, about 4 steps, 512x512) on your GPU. The web page only queues the job; the worker draws it and the
page polls until the image appears. If anything fails the recipe is still shown, with a "Try again" button.
Before drawing, the worker asks Ollama to unload its language model so the two models never fight over VRAM.

```bash
pip install -r requirements-ml.txt            # adds diffusers and accelerate (CUDA build of torch needed)
python manage.py runserver      # JOB_MODE=inline draws images in the web process
# remote setup: python manage.py run_worker on the GPU machine (see docs/DEPLOY.md)
```

The first image downloads about 7 GB from Hugging Face. SDXL-Turbo is released under a non-commercial research
licence, so check its Hugging Face page before using it in a product. Its output is an illustration of the dish, not
a photo, and the page says so.

```bash
python manage.py evaluate_images --n 12 --sheet docs/images.jpg --markdown docs/images.md
```

This draws 12 stored recipes and scores each picture against all 12 recipe names with CLIP. It reports the mean
matching similarity, the mean mismatched similarity, and how often a picture's own recipe is the best match
(chance is 1 in 12). Dish names that sound alike (two soups) will pull the score down, so treat it as a sanity check
that the model draws the right kind of dish, not as a measure of beauty.

Settings: `IMAGE_BACKEND` (`sdxl-turbo` or `fake` for UI work), `IMAGE_MODEL`, `IMAGE_STEPS`, `IMAGE_SIZE`, `IMAGE_OFFLOAD`,
`IMAGE_STALE_SECONDS`, `JOB_MODE` (`inline` or `remote`). Not built, on purpose: a food-specific LoRA. It needs a training set and
time, and the CLIP benchmark above is how you would show whether it helps.

## Results

Measured on one RTX 3060 machine. Every table comes from a command in this repo, so you can reproduce it.
The benchmarks are small, and each one says what it does and does not show.

**Recipe ranking** (`evaluate_matching --n 100 --wrong 1`): 100 queries over 5,000 recipes. Each query reveals 60% of a
recipe's ingredients and adds one wrong ingredient, which is what a detector mistake looks like. The task is to get the
original recipe back. This tests robustness to noise, not whether people like the recipe it picks.

| Method | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| Coverage only (naive) | 0.300 | 0.770 | 0.476 |
| Overlap (coverage + usage + missing) | 0.820 | 1.000 | 0.896 |
| Semantic only (MiniLM embeddings) | 0.340 | 0.470 | 0.399 |
| **Hybrid (all signals)** | **0.870** | **1.000** | **0.922** |

**Ingredient detection** (`evaluate_detection`): 68 of my own photos, 251 labelled ingredients, OWLv2 at 0.36 s per photo.
This is the weakest part of the project, and the review step exists because of it. Best F1 is about 0.21 (precision 0.22,
recall 0.20 at threshold 0.25). 53% of the labelled ingredients are outside the detector's vocabulary (spices, oils,
cooked food), which caps recall for any vocabulary-based detector. A hosted vision model would likely do better, but it
costs money and sends photos to a third party, so it is an optional backend, not the default.

**Recipe generation** (`evaluate_generation --n 20`, local Qwen2.5-7B through Ollama): 95% of recipes pass validation on
the first try and 100% after one retry. They use 99% of the pantry, at 12.8 s per recipe. "Valid" means it passed this
project's checks (pantry use, diet, time, structure). It does not mean the recipe tastes good.

**Dish images** (`evaluate_images --n 12`, SDXL-Turbo): scored with CLIP ViT-B/32 against all 12 recipe names.

| Metric | Value |
|---|---|
| Matching picture-caption similarity | 0.303 |
| Mismatched picture-caption similarity | 0.197 |
| Top-1 caption match | 100% (chance 8%) |
| Seconds per image | 5.5 mean (about 4 warm) on a 6 GB laptop GPU |

12 dishes is a small sample of mostly different dishes. Looking at the pictures, some drift: a "goat cheese spread" was
drawn as a salad with crackers. The pictures are labelled as AI illustrations in the app.

**Speed.** Ranking dropped from about 700 ms to 136 ms per query on 5,000 recipes after fetching only the needed columns
(results are identical, checked on random queries). Without wrong ingredients and over 200 queries, overlap alone and the
hybrid both reach Recall@1 0.94. The semantic signal mainly helps when the pantry is noisy (0.82 to 0.87 above).
Pictures took about 33 s each on this 6 GB laptop GPU because SDXL-Turbo in fp16 does not fit and spilled into system RAM
(confirmed with `nvidia-smi`: 5,987 of 6,144 MiB, 100% utilisation). `IMAGE_OFFLOAD=auto` now swaps model parts to RAM
deliberately on cards under 10 GB: 5.5 s mean per image over 12 images (about 4 s once warm; the first image takes about
21 s while the model loads), a 6x speedup with the same CLIP scores.

## Known issues

- Photo detection is weak (above), and recipe text and images are AI-made, so the app tells users to check them.
- The development machine is a 6 GB laptop GPU, so image speed there depends on the memory-saving mode; a 12 GB card needs none.
- Detection and generation run on one machine with one user in mind. There is no login, queue limit or rate limiting.

## Roadmap

0. Foundation (done)
1. Recipe library + discovery page (done)
2. Embedding-based retrieval (pgvector) (done)
3. Ingredient recognition with a user-correction step (done)
4. Recommendations + AI recipe generation (done)
5. Dish image generation (async) (done)
6. Evaluation and polish
7. Packaging and deployment
