# ChefVision demo script (about 3 minutes)

Before you start: Docker running (Postgres, Redis), `ollama` running, `celery -A config worker -l info --pool=solo`
in a second window, `python manage.py runserver`. Run one dish generation beforehand so both models are warm.

1. **Recipe discovery (20 s).** `/recipes/`: search "paneer", turn on Vegetarian and High protein, sort by Most protein.
   Say: "2,000+ stored recipes with real filters, all plain indexed SQL."
2. **Photo to ingredients (40 s).** `/cook/`: upload a photo of 3-4 ingredients. Show the review step: ticked items, unsure
   items, "Did we miss anything?". Say: "Detection is imperfect (F1 about 0.21 on my 68 photos), so the user always
   corrects it before anything is recommended." Add one missing ingredient by hand.
3. **Ranked recipes (30 s).** Click "Find recipes". Point at "You have 3 of 5", Missing chips and the match bar.
   Say: "Hybrid ranking: overlap plus vector similarity. 0.87 Recall@1 against 0.30 for naive coverage, even with a wrong
   ingredient in the pantry."
4. **AI recipe + image (60 s).** Click "Write a new recipe". Say: "A local 7B model through Ollama, constrained to a JSON
   schema, then validated in code: pantry use, diet, time. It retries once if it fails." While "Drawing your dish…"
   shows: "Celery worker, SDXL-Turbo, local GPU, nothing leaves this machine." Open the recipe: note the AI-generated label
   and safety notice.
5. **Honest close (30 s).** Show `docs/` benchmarks and the README "Known issues". Say what you would improve: a
   better detector (vocabulary ceiling is 47% recall) and a food-tuned image model.

Likely questions: Why local models? (zero cost, privacy, and it shows the whole pipeline.) How do you know it works?
(every number comes from an `evaluate_*` command in the repo.) What would you do with more time? (A food LoRA, a
larger labelled photo set, human ratings of recipe quality.)
