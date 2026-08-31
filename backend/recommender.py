"""
recommender.py
---------------
The "AI/ML Implementation" core of the project. Three jobs:

  1. Recommendation engine  -> TF-IDF + cosine similarity between the
     learner's goal text and every course's description (this is a
     classic, explainable content-based recommender - the same family
     of technique used in the CitiFix TF-IDF/LinearSVC work, applied here
     to matching instead of classification).

  2. Learning path generator -> Recommended courses often depend on
     prerequisite courses the learner hasn't taken. We build a directed
     graph of prerequisites and topologically sort it, so the roadmap is
     never "do Deep Learning before Python". networkx.topological_generations
     conveniently groups independent courses into the same "milestone".

  3. Explanation generator -> for every recommended course we produce a
     human-readable reason (which skills matched, how similar the goal
     text was, or why it's required as a prerequisite).
"""

import json
import os
from typing import List, Dict, Optional
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from models import Course, LearnerProfile, RecommendedCourse

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "courses.json")

# Difficulty is treated as an ordinal scale so we can allow a learner to
# reach ONE level above their current one (growth), but not jump straight
# from beginner to advanced content.
LEVEL_RANK = {"beginner": 0, "intermediate": 1, "advanced": 2}


class RecommendationEngine:
    def __init__(self, data_path: str = DATA_PATH):
        with open(data_path, "r") as f:
            raw = json.load(f)
        self.courses: Dict[str, Course] = {c["id"]: Course(**c) for c in raw}
        self._build_index()

    # ---------- setup ----------
    def _build_index(self):
        """Builds the TF-IDF matrix once at startup. Each course is turned
        into a single 'document' = title + description + skills, so the
        vectorizer captures both the free-text explanation and the
        structured skill tags."""
        self.course_ids = list(self.courses.keys())
        corpus = [self._course_text(self.courses[cid]) for cid in self.course_ids]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.course_matrix = self.vectorizer.fit_transform(corpus)

    @staticmethod
    def _course_text(course: Course) -> str:
        return f"{course.title} {course.description} {' '.join(course.skills)}"

    def build_vocabulary(self) -> List[str]:
        """Every distinct skill tag across the catalog. Used by nlu.py to
        detect which interests a learner mentioned in free text."""
        vocab = set()
        for c in self.courses.values():
            vocab.update(c.skills)
        return sorted(vocab)

    # ---------- recommendation ----------
    def recommend(
        self,
        profile: LearnerProfile,
        top_n: int = 6,
    ) -> List[RecommendedCourse]:
        """Finds the courses that best match the learner's GOAL, regardless
        of difficulty. Difficulty is not used to hide the destination
        course (e.g. an absolute beginner asking about computer vision
        should still see 'Computer Vision Basics' as the target) - it is
        instead used later by build_path()/dashboard to figure out which
        milestone the learner should be actively working on right now.
        The prerequisite chain (added in build_path) is what actually
        keeps the roadmap difficulty-appropriate and sequenced."""
        query_text = f"{profile.goal_text} {' '.join(profile.interests)}".strip()
        if not query_text:
            query_text = "general beginner introduction"

        query_vec = self.vectorizer.transform([query_text])
        sims = cosine_similarity(query_vec, self.course_matrix).flatten()

        scored = []
        for idx, cid in enumerate(self.course_ids):
            if cid in profile.completed_courses:
                continue
            if cid in profile.disliked_courses:
                continue
            if sims[idx] < 0.08:
                continue
            scored.append((cid, float(sims[idx])))

        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:top_n]

        results = []
        for cid, score in top:
            course = self.courses[cid]
            explanation = self._explain(course, profile, score)
            results.append(
                RecommendedCourse(
                    course=course, similarity_score=round(score, 3),
                    explanation=explanation, milestone=0,  # filled in by build_path
                )
            )
        return results

    def _explain(self, course: Course, profile: LearnerProfile, score: float) -> str:
        matched_skills = [s for s in course.skills if s in profile.interests]
        matched_words = [
            w for w in course.description.lower().split()
            if w.strip(".,") in profile.goal_text.lower()
        ]
        reasons = []
        if matched_skills:
            reasons.append(f"matches your interest in {', '.join(matched_skills)}")
        if score > 0.15:
            reasons.append(f"strongly aligns with your stated goal ({score:.0%} text match)")
        elif score > 0:
            reasons.append(f"relates to your stated goal ({score:.0%} text match)")
        learner_rank = LEVEL_RANK.get(profile.experience_level, 0)
        course_rank = LEVEL_RANK.get(course.difficulty, 0)
        if course_rank > learner_rank:
            reasons.append(
                f"is your target ({course.difficulty} level) - the milestones "
                f"before it build up the prerequisite skills first"
            )
        else:
            reasons.append(f"is suited to your current ({course.difficulty}) level")
        return "Recommended because it " + "; ".join(reasons) + "."

    # ---------- path generation ----------
    def build_path(
        self, recommended: List[RecommendedCourse], profile: LearnerProfile
    ) -> List[RecommendedCourse]:
        """Expands recommended courses with any missing prerequisites,
        builds a dependency DAG, and orders everything into milestones
        using topological generations (courses with no dependency between
        them land in the same milestone -> learner can do them in any
        order / in parallel)."""
        needed_ids = set()
        for rc in recommended:
            needed_ids.add(rc.course.id)
            needed_ids.update(self._missing_prereqs(rc.course.id, profile.completed_courses))

        graph = nx.DiGraph()
        for cid in needed_ids:
            graph.add_node(cid)
            for prereq in self.courses[cid].prerequisites:
                if prereq in needed_ids:
                    graph.add_edge(prereq, cid)

        by_id = {rc.course.id: rc for rc in recommended}
        ordered: List[RecommendedCourse] = []
        try:
            generations = list(nx.topological_generations(graph))
        except nx.NetworkXUnfeasible:
            generations = [[cid] for cid in needed_ids]  # fallback if a cycle sneaks in

        for milestone_idx, generation in enumerate(generations, start=1):
            for cid in generation:
                if cid in by_id:
                    rc = by_id[cid]
                else:
                    # implicit prerequisite the learner didn't ask for directly
                    course = self.courses[cid]
                    rc = RecommendedCourse(
                        course=course, similarity_score=0.0,
                        explanation=f"Required prerequisite before you can take later courses in this path.",
                        milestone=0,
                    )
                rc.milestone = milestone_idx
                ordered.append(rc)
        return ordered

    def _missing_prereqs(self, course_id: str, completed: List[str]) -> set:
        """Walk prerequisites recursively (a course's prereq can itself have
        a prereq) and return every ancestor not already completed."""
        missing = set()
        stack = [course_id]
        while stack:
            cid = stack.pop()
            course = self.courses.get(cid)
            if not course:
                continue
            for p in course.prerequisites:
                if p not in completed and p not in missing:
                    missing.add(p)
                    stack.append(p)
        return missing

    # ---------- feedback ----------
    def apply_feedback(self, profile: LearnerProfile, course_id: str, action: str) -> LearnerProfile:
        course = self.courses.get(course_id)
        if not course:
            return profile
        if action == "completed" and course_id not in profile.completed_courses:
            profile.completed_courses.append(course_id)
            for s in course.skills:
                if s not in profile.skills_acquired:
                    profile.skills_acquired.append(s)
        elif action == "like" and course_id not in profile.liked_courses:
            profile.liked_courses.append(course_id)
            for s in course.skills:
                if s not in profile.interests:
                    profile.interests.append(s)
        elif action == "dislike" and course_id not in profile.disliked_courses:
            profile.disliked_courses.append(course_id)
        return profile

    def get_all_courses(self) -> List[Course]:
        return list(self.courses.values())
