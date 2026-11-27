# Deploying ChefVision for free

Two parts:

- **The website** (always on): Render free web service + Neon free Postgres (with pgvector).
- **The AI worker** (on when you want AI features): your laptop's GPU, or a free Colab/Kaggle T4. It picks up jobs
  (read photo, write recipe, draw dish) from the database queue. When it is off, the site still lets people browse and
  search by typing, and the cook page says "AI kitchen offline".

## 0. Before you publish

- The recipes come from the Food.com dataset on Kaggle. Check its licence before redistributing recipe text publicly.
  The safe option is a smaller sample with credit (the site footer already credits it).
- SDXL-Turbo has a non-commercial research licence. Fine for a portfolio, check before anything commercial.

## 1. Push the code to GitHub

```powershell
git init ; git add . ; git commit -m "ChefVision"
git branch -M main
git remote add origin https://github.com/YOUR-NAME/chefvision.git
git push -u origin main
```

Never commit `.env` or `data/` (both are git-ignored).

## 2. Create the database (Neon)

1. Sign up at neon.tech, create a project, copy the connection string (it ends in `?sslmode=require`).
2. In the Neon SQL editor run: `CREATE EXTENSION IF NOT EXISTS vector;`

## 3. Load recipes into Neon (from your computer)

The free database is small, so load a sample, not the whole dataset.

```powershell
$env:DATABASE_URL = "postgresql://...your Neon string..."
python manage.py migrate
python manage.py import_recipes --limit 2000
python manage.py embed_recipes
```

## 4. Deploy the website (Render)

1. render.com > New > Blueprint > pick your GitHub repo (it reads `render.yaml`).
2. When asked for `DATABASE_URL`, paste the Neon string.
3. Optional: add `GITHUB_URL` with your repo address so the footer links to it.
4. After the build, open `https://<name>.onrender.com/health/`. Expect `"status": "ok"`.

The free service sleeps after idle time, so the first visit can take about a minute to wake.

## 5. Start the AI worker

**On your laptop** (the repo set up as in the README, Ollama installed and `qwen2.5:7b-instruct` pulled):

```powershell
$env:DATABASE_URL = "postgresql://...your Neon string..."
$env:JOB_MODE = "remote"
python manage.py run_worker
```

**On free Colab:** open `deploy/colab_worker.ipynb`, set `REPO_URL`, choose a T4 GPU runtime and run the cells. Leave the last
cell running. A free session lasts a few hours.

Within a few seconds `/health/` shows `ai_worker` online and the cook page enables photo upload and recipe writing.

## Things to know

- Visitors share your worker. A rate limit (per visitor) and a queue cap protect it; stale jobs expire.
- Uploaded photos are removed from the queue as soon as the job finishes.
- Neon scales to zero when idle, so the first request after a quiet period is slower.
- Photo detection is the weakest part (best F1 about 0.21 in this repo's benchmark). Typed search is the reliable path.
