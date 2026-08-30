# Pathfinder — AI-Powered Personalized Learning Path Recommender

An intelligent learning assistant that turns a free-text goal ("I'm a beginner in
Python and want to become a computer vision engineer") into a structured,
prerequisite-aware learning roadmap — with explanations for every recommendation
and a feedback loop that adapts as the learner progresses.

## Problem it solves
Online platforms recommend individual courses well, but rarely sequence them into
a coherent path toward a *goal*. This project builds that missing layer: it
understands the learner's profile, finds the best-matching destination courses,
works out every prerequisite standing between the learner and that destination,
and orders everything into milestones.

## Architecture

```
┌─────────────────┐        HTTP/JSON        ┌──────────────────────────┐
│   Frontend       │ ───────────────────────▶│   FastAPI Backend        │
│  (index.html)    │◀─────────────────────── │                          │
│  chat + roadmap  │                          │  nlu.py        (parse)  │
│  + dashboard     │                          │  recommender.py (TF-IDF)│
└─────────────────┘                          │  models.py     (schema) │
                                              │  main.py       (routes) │
                                              └──────────────────────────┘
                                                          │
                                                data/courses.json
                                              (31-course sample catalog)
```

### AI/ML techniques used
1. **NLU (`nlu.py`)** — rule/keyword-based extraction of experience level
   (beginner/intermediate/advanced) and interest keywords from free text. Chosen
   over a black-box LLM call so every classification is explainable in a demo
   ("why beginner?" → because the message matched a specific phrase) and the app
   runs fully offline with no API key.
2. **Content-based recommendation (`recommender.py`)** — a `TfidfVectorizer`
   turns every course's title+description+skills into a vector; the learner's
   goal text + interests are vectorized the same way, and `cosine_similarity`
   ranks every course by how well it matches the stated goal. This is the same
   family of technique as the TF-IDF work used elsewhere (e.g. text
   classification pipelines), applied here to matching instead of labeling.
3. **Path generation (`recommender.py: build_path`)** — recommended "destination"
   courses are expanded with every missing prerequisite (recursively), a
   `networkx.DiGraph` is built from the prerequisite edges, and
   `topological_generations` orders everything into milestones — courses with no
   dependency on each other land in the same milestone (can be done in parallel),
   while dependent courses always appear in a later milestone.
4. **Explanation generation** — every recommended course gets a plain-English
   reason: which interests it matches, the TF-IDF similarity score, whether it's
   at the learner's current level or a "stretch" target reached via the
   milestones before it.
5. **Feedback loop (`/api/feedback`)** — marking a course *completed* adds its
   skills to the learner's profile and removes it (and now-satisfied
   prerequisites) from future recommendations; *like* reinforces those skills as
   interests; *dislike* excludes the course going forward. The next call to
   `/api/chat` or `/api/dashboard` regenerates the path against the updated
   profile — this is how the system "adapts based on user feedback and progress"
   without needing to retrain anything.

## Project structure
```
learning-path-recommender/
├── backend/
│   ├── main.py            FastAPI app & routes
│   ├── models.py          Pydantic request/response schemas
│   ├── nlu.py             Free-text → structured profile signals
│   ├── recommender.py     TF-IDF matching + prerequisite path builder
│   ├── data/courses.json  Sample course catalog (31 courses)
│   └── requirements.txt
└── frontend/
    └── index.html         Chat UI + roadmap "trail" + progress dashboard
```

## Running it locally

**Backend**
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
API docs auto-generated at `http://localhost:8000/docs`.

**Frontend**
Just open `frontend/index.html` in a browser (it calls `http://localhost:8000`
directly — no build step needed). For a quick local static server instead of
opening the file directly:
```bash
cd frontend
python3 -m http.server 5500
```
then visit `http://localhost:5500`.

## API endpoints
| Method | Path                      | Purpose                                   |
|--------|---------------------------|--------------------------------------------|
| GET    | `/api/health`             | Liveness check                             |
| GET    | `/api/courses`            | List the full course catalog               |
| POST   | `/api/chat`                | Send a free-text goal, get back a roadmap  |
| POST   | `/api/feedback`            | Mark a course completed/liked/disliked     |
| GET    | `/api/learner/{id}`        | Fetch a learner's stored profile           |
| GET    | `/api/dashboard/{id}`      | Progress stats + next recommended steps    |

## What to build next (beyond this MVP)
- Swap the in-memory `LEARNERS` dict for MongoDB/Postgres persistence.
- Add a proper learner-facing chart (skill radar / timeline) on the dashboard.
- Expand the course catalog and prerequisite graph (currently a 31-course sample
  spanning programming, data, AI/ML, web and DevOps).
- Optionally swap the rule-based NLU for an LLM call for messier, longer
  free-text goals, while keeping the TF-IDF recommender and prerequisite graph
  as the explainable backbone.

## Known limitations (for the challenges/limitations write-up)
- The course catalog is a hand-authored sample (31 entries), not scraped from a
  real platform — recommendation quality is bounded by how well course text is
  written.
- NLU is keyword-based, so very indirect or sarcastic goal descriptions won't be
  parsed correctly.
- Learner data is in-memory (resets on server restart) — fine for a demo, not
  for production.
