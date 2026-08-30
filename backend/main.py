"""
main.py
-------
FastAPI entrypoint. Ties together:
  nlu.py         -> understands what the learner typed
  recommender.py -> figures out which courses fit + orders them into a path
  models.py      -> request/response contracts

Learner profiles are kept in a simple in-memory dict (LEARNERS). For a
real submission you'd swap this for MongoDB/Postgres exactly like the
Beanie/MongoDB pattern used in CitiFix - the API surface would not change,
only `LEARNERS[id] = profile` becomes `await Learner.find_one(...)`.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict

from models import (
    ChatRequest, ChatResponse, FeedbackRequest, LearnerProfile,
    DashboardResponse, Course,
)
from nlu import parse_message
from recommender import RecommendationEngine

app = FastAPI(title="AI-Powered Personalized Learning Path Recommender")

# Allow the frontend (served from a different origin/port) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = RecommendationEngine()
VOCABULARY = engine.build_vocabulary()

# In-memory "database" of learner profiles, keyed by learner_id.
LEARNERS: Dict[str, LearnerProfile] = {}


def get_or_create_profile(learner_id: str) -> LearnerProfile:
    if learner_id not in LEARNERS:
        LEARNERS[learner_id] = LearnerProfile(id=learner_id)
    return LEARNERS[learner_id]


@app.get("/api/health")
def health():
    return {"status": "ok", "courses_loaded": len(engine.courses)}


@app.get("/api/courses", response_model=list[Course])
def list_courses():
    return engine.get_all_courses()


@app.get("/api/learner/{learner_id}", response_model=LearnerProfile)
def get_learner(learner_id: str):
    if learner_id not in LEARNERS:
        raise HTTPException(status_code=404, detail="Learner not found")
    return LEARNERS[learner_id]


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """The conversational endpoint. Learner sends free text describing
    their goal; we parse it, update their profile, and return both a
    natural-language reply and the structured learning path."""
    profile = get_or_create_profile(req.learner_id)

    level, interests, goal_text = parse_message(req.message, VOCABULARY)
    profile.experience_level = level
    for i in interests:
        if i not in profile.interests:
            profile.interests.append(i)
    profile.goal_text = goal_text  # latest message drives the TF-IDF query

    recommended = engine.recommend(profile, top_n=6)
    path = engine.build_path(recommended, profile)

    reply = (
        f"Got it! Based on what you shared, I'm treating you as a "
        f"{level} learner"
        + (f" interested in {', '.join(interests)}" if interests else "")
        + f". I've built a {len(path)}-step roadmap across "
        f"{max((rc.milestone for rc in path), default=0)} milestones below."
    )

    return ChatResponse(
        reply=reply,
        detected_goal=goal_text,
        detected_level=level,
        detected_interests=interests,
        learning_path=path,
    )


@app.post("/api/feedback", response_model=LearnerProfile)
def feedback(req: FeedbackRequest):
    """Adapts future recommendations: completing a course marks its skills
    as acquired (so it won't be re-recommended and unlocks its downstream
    courses); liking a course reinforces those skills as interests;
    disliking removes it from future suggestions."""
    if req.learner_id not in LEARNERS:
        raise HTTPException(status_code=404, detail="Learner not found")
    profile = LEARNERS[req.learner_id]
    profile = engine.apply_feedback(profile, req.course_id, req.action)
    LEARNERS[req.learner_id] = profile
    return profile


@app.get("/api/dashboard/{learner_id}", response_model=DashboardResponse)
def dashboard(learner_id: str):
    if learner_id not in LEARNERS:
        raise HTTPException(status_code=404, detail="Learner not found")
    profile = LEARNERS[learner_id]

    completed = profile.completed_courses
    total_hours = sum(
        engine.courses[c].duration_hours for c in completed if c in engine.courses
    )
    recommended = engine.recommend(profile, top_n=4)
    path = engine.build_path(recommended, profile)
    milestones_total = max((rc.milestone for rc in path), default=0)

    total_catalog = len(engine.courses)
    completion_pct = round((len(completed) / total_catalog) * 100, 1) if total_catalog else 0.0

    return DashboardResponse(
        learner_id=learner_id,
        total_courses_completed=len(completed),
        total_hours_completed=total_hours,
        skills_acquired=profile.skills_acquired,
        experience_level=profile.experience_level,
        completion_percentage=completion_pct,
        next_recommended=path,
        milestones_total=milestones_total,
        milestones_completed=0,
    )
