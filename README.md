# ChefVision

**Show it your ingredients. It finds recipes, writes a new one, and draws the dish.**

ChefVision is an AI cooking assistant built with Django. Type what is in your kitchen or upload photos, correct the
list it reads, and get ranked recipes from a stored library. If nothing fits, a local language model writes a new recipe
from your pantry and a diffusion model draws a picture of it.

**Live site:** <https://chefvision.onrender.com> (free hosting, so the first visit can take about a minute to wake up)

The AI features (photo reading, recipe writing, dish pictures) run on a GPU worker that the author starts on demand.
When it is off, browsing and typed search still work and the cook page says "AI kitchen offline". That is by design:
the whole project runs on free tools, with no paid APIs.

**Stack:** Django 5.2 · Django REST Framework · HTMX · PostgreSQL + pgvector · OWLv2 · Ollama (Qwen2.5-7B) ·
SDXL-Turbo · CLIP · sentence-transformers / fastembed · Docker · Render + Neon · GitHub Actions

### Demo (66s walkthrough)

[![Watch the ChefVision demo](docs/demo-poster.jpg)](docs/demo.mp4)

*Click the preview above to watch the full walkthrough (typed search, filters, AI recipe + dish picture, ingredient photo detection, and library).*


![ChefVision home page](docs/screenshots/home.png)

| Cook with what you have | Check the results |
|---|---|
| ![Cook page](docs/screenshots/cook.png) | ![Ranked recipes](docs/screenshots/cook-results.png) |

| AI writes a recipe and draws it | The AI gallery |
|---|---|
| ![Generated recipe with picture](docs/screenshots/cook-generated.png) | ![AI gallery](docs/screenshots/gallery.png) |

---

## What it does

| Step | What happens | How |
|---|---|---|
| 1. Show | Photos, camera snapshot, short video, or typed text | Video frames are sampled in the browser; photos are processed in memory and never stored |
| 2. Check | The app lists what it found; you tick, untick and add items | Photo detection is imperfect (see Results), so a human review step is built in |
| 3. Choose | About four ranked recipes, with a "Show more recipes" step | Hybrid ranking: ingredient overlap + usage + semantic similarity + missing penalty |
| 4. Create | "Write a new recipe" generates one from your pantry and draws it | Local LLM with a JSON schema, code validation and one retry; SDXL-Turbo for the picture |

Other pages: a recipe library with filters (diet, time, snacks, high protein), an AI gallery of generated dishes, and an
About page. Recipe pages have a print layout.

## How it is built

```
 Browser (HTMX, vanilla JS)
        |
        v
 Django web app  ---- reads/writes ---->  PostgreSQL + pgvector
 (Render, free)                           (Neon, free)
        |                                       ^
        | queues a Job (detect / recipe / image)|
        +---------------------------------------+
                                                |  SELECT ... FOR UPDATE SKIP LOCKED
                                                v
                                      GPU worker: manage.py run_worker
                                      (your laptop or a free Colab/Kaggle T4)
                                      OWLv2 · Ollama · SDXL-Turbo
```

Key decisions:

- **A job queue in Postgres, not Celery/Redis.** The web app only queues work. A worker anywhere claims jobs with
  `SELECT ... FOR UPDATE SKIP LOCKED`, so a free-hosted site can use a GPU it does not own. The worker sends a heartbeat so the
  site knows whether the AI kitchen is online.
- **Two modes.** `JOB_MODE=inline` (default) runs jobs inside the web process, so local use needs one command.
  `JOB_MODE=remote` only queues, for the public deployment.
- **Pictures live in the database** as JPEG bytes and are served with cache headers, because free hosts have no persistent disk.
- **Guard rails for a public site:** per-visitor rate limits (salted hash of the IP), a queue cap, stale-job expiry,
  and photos removed from the job record when it finishes.
- **Hardening:** `PRODUCTION=1` enforces a real secret key, HTTPS redirects, secure cookies, HSTS, a Content-Security-Policy
  and a Permissions-Policy. Static files are served with WhiteNoise.

## Quick start (everything on your computer)

Requirements: Python 3.11+, Docker (for Postgres), and for the AI features an NVIDIA GPU plus [Ollama](https://ollama.com).

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
docker compose up -d                 # Postgres with pgvector
python manage.py migrate
python manage.py import_recipes --limit 500 --reset   # needs data/RAW_recipes.csv (see "Recipe data")
python manage.py embed_recipes
python manage.py runserver
```

Open <http://localhost:8000>. Health check: <http://localhost:8000/health/> should show `"status": "ok"`.

To turn on the AI features locally:

```powershell
pip install -r requirements-ml.txt   # install a CUDA build of torch first if you have an NVIDIA GPU
ollama pull qwen2.5:7b-instruct      # about 4.7 GB
python manage.py runserver           # JOB_MODE=inline runs the models inside the web process
```

Want to work on the interface without any models? Set `LLM_BACKEND=fake`, `DETECTOR_BACKEND=fake`,
`IMAGE_BACKEND=fake` and `EMBEDDER_BACKEND=hash` in `.env`.

## Deploying it

The public setup uses Render (website), Neon (database) and a GPU worker you start yourself.
Step-by-step instructions: **[docs/DEPLOY.md](docs/DEPLOY.md)**.

To start the AI worker (laptop, with `DATABASE_URL` saved in `.env`):

```powershell
ollama serve                         # skip if Ollama already runs
python manage.py run_worker
```

Leave it running while you want the AI features on; close it to turn them off. No GPU of your own? Run the worker on a
free Kaggle GPU with `deploy/kaggle_worker.ipynb` (Run All = on). It switches itself off after 30 idle minutes
(`--idle-exit 30`) so free GPU hours are not wasted. A Colab version is in `deploy/colab_worker.ipynb`.

## Results

Measured on one RTX 3060 laptop (6 GB). Every number comes from a command in this repo, so you can reproduce it.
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

Without wrong ingredients (200 queries), overlap alone and the hybrid both reach Recall@1 0.94, so the semantic signal
mainly helps when the pantry is noisy. Ranking takes about 136 ms per query on 5,000 recipes.

**Ingredient detection** (`evaluate_detection`): 68 of the author's own photos, 251 labelled ingredients, OWLv2 at 0.36 s
per photo. This is the weakest part of the project, and the review step exists because of it. Best F1 is about 0.21
(precision 0.22, recall 0.20 at threshold 0.25). 53% of the labelled ingredients are outside the detector's vocabulary
(spices, oils, cooked food), which caps recall for any vocabulary-based detector. A hosted vision model would likely do
better, but it costs money and sends photos to a third party, so it is an optional backend, not the default.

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

12 dishes is a small sample of mostly different dishes. Some pictures drift: a "goat cheese spread" was drawn as a salad
with crackers. The app labels pictures as AI illustrations.

Pictures first took about 33 s each because SDXL-Turbo in fp16 does not fit in 6 GB and spilled into system RAM
(`nvidia-smi` showed 5,987 of 6,144 MiB at 100% utilisation). `IMAGE_OFFLOAD=auto` now moves model parts to RAM on purpose
on cards under 10 GB, which gives 5.5 s per image with the same CLIP scores. A 12 GB card needs no offloading.

## How the parts work

<details>
<summary><b>Recipe data and import</b></summary>

Download `RAW_recipes.csv` from the Food.com Recipes and Interactions dataset on Kaggle into `data/` (git-ignored).
The importer drops low-quality rows (absurd durations, malformed fields), normalises ingredient names into an
`Ingredient` table, derives `diet` (veg / egg / nonveg), protein in grams and high-protein / snack flags, and samples
with quotas so every discovery filter has results.

```powershell
python manage.py import_recipes --limit 500 --reset
```
</details>

<details>
<summary><b>Ranking</b></summary>

Hard filters (diet, time, snack, high-protein) are applied first. Each remaining recipe that shares an ingredient with the
pantry is scored from four signals:

| Signal | Meaning | Default weight |
|---|---|---|
| Coverage | share of the recipe's ingredients you have ("can I make it?") | 0.45 |
| Usage | share of *your* ingredients the recipe uses ("does it use what I have?") | 0.20 |
| Semantic similarity | cosine similarity of MiniLM embeddings (pgvector, HNSW) | 0.20 |
| Missing penalty | penalty for each ingredient you lack, saturating at 8 | 0.15 |

Matching is word-based and ignores descriptors ("fresh", "chopped"); "chicken" earns partial credit against
"chicken breast". Salt, oil, water, sugar and flour are assumed available unless turned off. Weights live in
`RANKING_WEIGHTS` in `config/settings.py`. If the embedding model is unavailable the app falls back to overlap-only
ranking. The web server uses `fastembed` (small ONNX model, no PyTorch); local development can use sentence-transformers.

API example:

```powershell
curl.exe -X POST localhost:8000/api/match/ -H "Content-Type: application/json" -d "{\"ingredients\": [\"chicken\", \"tomato\", \"rice\"], \"diet\": \"nonveg\", \"limit\": 5}"
```
</details>

<details>
<summary><b>Photo detection</b></summary>

`DETECTOR_BACKEND` in `.env`:

| Backend | What it is | Notes |
|---|---|---|
| `owlv2` (default) | Local open-vocabulary detector (Google OWLv2) queried with `core/detection/vocabulary.py` | Runs on your GPU, photos stay on your machine. Only recognises vocabulary items. |
| `vlm` | Hosted Claude vision model | `pip install -r requirements-vlm.txt` and set `ANTHROPIC_API_KEY`. Not vocabulary-limited, but photos go to a third party. |
| `fake` | Canned results | For UI work and tests. |

Thresholds (`DETECTION_THRESHOLD` shows an item, `DETECTION_LIKELY` pre-ticks it) were chosen with the benchmark.

```powershell
python manage.py detect_image path\to\photo.jpg
python manage.py check_vocabulary
python manage.py evaluate_detection --init          # creates data/eval_photos/labels.json
python manage.py evaluate_detection --backend owlv2 vlm --markdown docs/detection.md
```

A photo shows what is visible, not quantities, freshness, spices or what is inside jars, so the review step always lets
the user add items.
</details>

<details>
<summary><b>Recipe generation</b></summary>

A local model served by Ollama is asked for JSON that matches a schema. Every reply is then checked in code before it is
saved: at least half of the non-staple ingredients must come from the pantry, at most 3 extras, diet and time limits
respected, sensible step and ingredient counts. A failed check triggers one retry that shows the model what was wrong. If
it still fails, the user sees a plain error, not a bad recipe. Generated recipes are stored with `source = generated`,
labelled "AI-generated", and never mixed into stored-recipe search.

```powershell
python manage.py generate_recipe "chicken, tomato, rice" --diet nonveg
python manage.py evaluate_generation --n 20 --markdown docs/generation.md
```

Settings: `LLM_BACKEND`, `OLLAMA_URL`, `OLLAMA_MODEL`, `OLLAMA_TIMEOUT`.
</details>

<details>
<summary><b>Dish images</b></summary>

SDXL-Turbo (about 4 steps, 512x512) draws each generated recipe. Before drawing, the worker asks Ollama to unload its
language model so the two never fight over VRAM. If drawing fails, the recipe is still shown with a "Draw it again"
button. The first image downloads about 7 GB from Hugging Face.

```powershell
python manage.py evaluate_images --n 12 --sheet docs/images.jpg --markdown docs/images.md
```

Settings: `IMAGE_BACKEND`, `IMAGE_MODEL`, `IMAGE_STEPS`, `IMAGE_SIZE`, `IMAGE_OFFLOAD` (`auto`, `none`, `model`,
`sequential`), `IMAGE_STALE_SECONDS`.

Not built, on purpose: a food-specific LoRA. It needs a training set and time, and the CLIP benchmark above is how you
would show whether it helps.
</details>

## Project layout

```
config/            Django project (settings, urls)
core/              Models, importer, matching + ranking, embeddings, views, job queue
core/detection/    Ingredient detectors (OWLv2, hosted vision, fake), vocabulary, image safety, metrics
core/generation/   Prompting, Ollama client, recipe validation
core/imaging/      SDXL-Turbo backend, prompts, CLIP alignment scoring
core/jobs.py       Postgres job queue, rate limits, worker heartbeat
core/management/   import_recipes, embed_recipes, run_worker, evaluate_* benchmarks
static/            CSS design system, capture.js (camera + video), vendored htmx
templates/         Pages and HTMX partials
deploy/            Kaggle and Colab worker notebooks
scripts/           record_demo.py (Playwright + ffmpeg demo recorder)
docs/              DEPLOY.md, DEMO.md, RESUME.md, benchmark reports
```

## Demo video

`scripts/record_demo.py` records a short demo with Playwright and trims it with ffmpeg: it drives the real site, shows a
visible pointer, cuts the dead time while the AI is working, and encodes an mp4 under 10 MB (GitHub's upload limit).

```powershell
pip install -r requirements-demo.txt ; playwright install chromium
winget install Gyan.FFmpeg                       # then open a new terminal
python manage.py runserver                       # with ollama serve running, so the AI scenes are real
python scripts/record_demo.py --photo path\to\fridge.jpg
```

It writes `docs/demo.mp4` and `docs/demo-poster.jpg`. Options: `--base https://...` to record the public site,
`--no-ai` to skip the scenes that need the GPU worker, `--pace 0.5` for a faster video, `--max-mb`, `--width`.

## Testing

```powershell
python manage.py test core --noinput
```

192 tests cover importing, ranking, detection, generation validation, the job queue, image storage, pages, security
headers and production settings. They use fake model backends, so they run offline in a few seconds. GitHub Actions runs
them on every push (`.github/workflows/ci.yml`).

## Known issues and limits

- Photo detection is weak (best F1 about 0.21). Typed search is the dependable path, and the review step exists for this reason.
- Recipes and pictures are AI-made and not tested by a cook. The app tells users to check allergens and cook food thoroughly.
- The AI features are only available while the author's worker is running.
- Free hosting sleeps when idle and the free database scales to zero, so the first request after a quiet period is slow.
- There are no user accounts. Public use is protected by rate limits and a queue cap, not by login.
- Ranking is done in Python after an ingredient pre-filter, which is comfortable at a few thousand recipes. A much larger
  library would need a smarter candidate query.

## Credits and licences

- Recipes: [Food.com Recipes and Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions)
  dataset on Kaggle. Check its licence before redistributing recipe text.
- Models: OWLv2 (Google), Qwen2.5-7B-Instruct (Alibaba, through Ollama), SDXL-Turbo (Stability AI, non-commercial
  research licence), CLIP (OpenAI), all-MiniLM-L6-v2 (sentence-transformers).
- Fonts: Bricolage Grotesque and Source Serif 4 (Google Fonts). Interactions: [htmx](https://htmx.org).
- Code: MIT licence, see [LICENSE](LICENSE).

Built by Pranjal Singh.
