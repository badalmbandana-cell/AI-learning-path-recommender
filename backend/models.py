"""
models.py
---------
Pydantic models = the "shape" of every piece of data flowing through the API.
FastAPI uses these to auto-validate incoming JSON and auto-generate the
/docs (Swagger) page, which examiners often check first.
"""

from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class Course(BaseModel):
    id: str
    title: str
    description: str
    domain: str
    skills: List[str]
    prerequisites: List[str] = Field(default_factory=list)  # list of course ids
    difficulty: str  # beginner | intermediate | advanced
    duration_hours: int
    type: str  # course | project | assessment


class ChatRequest(BaseModel):
    learner_id: str
    message: str


class FeedbackRequest(BaseModel):
    learner_id: str
    course_id: str
    action: str  # "completed" | "like" | "dislike" | "skip"


class RecommendedCourse(BaseModel):
    course: Course
    similarity_score: float
    explanation: str
    milestone: int  # grouping/order in the roadmap


class ChatResponse(BaseModel):
    reply: str
    detected_goal: Optional[str] = None
    detected_level: Optional[str] = None
    detected_interests: List[str] = Field(default_factory=list)
    learning_path: List[RecommendedCourse] = Field(default_factory=list)


class LearnerProfile(BaseModel):
    id: str
    goal_text: str = ""
    interests: List[str] = Field(default_factory=list)
    experience_level: str = "beginner"
    completed_courses: List[str] = Field(default_factory=list)
    liked_courses: List[str] = Field(default_factory=list)
    disliked_courses: List[str] = Field(default_factory=list)
    skills_acquired: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class DashboardResponse(BaseModel):
    learner_id: str
    total_courses_completed: int
    total_hours_completed: int
    skills_acquired: List[str]
    experience_level: str
    completion_percentage: float
    next_recommended: List[RecommendedCourse]
    milestones_total: int
    milestones_completed: int
