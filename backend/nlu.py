"""
nlu.py
------
"Conversational interface" requirement -> the learner types a free-text
sentence like: "I'm a beginner in Python and want to become a computer
vision engineer". This module extracts structured signals from that text:

  1. experience_level  -> beginner / intermediate / advanced
  2. interests/domains -> which skill keywords they mentioned
  3. goal_text          -> the raw sentence, kept as-is so the recommender
                           can later run TF-IDF similarity against it
                           (this is what actually finds the RIGHT courses,
                           the keyword step below is just a lightweight
                           signal used for level + explanations)

We deliberately avoid needing an external LLM API here: a rule/keyword
based NLU is fully explainable in a viva ("why did you classify this as
intermediate?") and needs no API key / internet call to run live.
"""

import re
from typing import List, Tuple

# Keyword buckets. In a production system this would be a trained
# intent classifier; for an explainable MVP, curated keyword sets are enough.
BEGINNER_HINTS = [
    "beginner", "new to", "just started", "no experience", "never coded",
    "fresher", "starting out", "from scratch", "basics", "don't know"
]
INTERMEDIATE_HINTS = [
    "intermediate", "some experience", "familiar with", "worked on",
    "have used", "know the basics", "comfortable with"
]
ADVANCED_HINTS = [
    "advanced", "expert", "experienced", "professional", "senior",
    "years of experience", "already know"
]


def detect_experience_level(text: str) -> str:
    """Scan the message for level-indicating phrases. First match wins,
    checked from most-specific (advanced) to least, so a sentence like
    'advanced in Python but beginner in ML' still leans toward what the
    learner emphasized first."""
    lowered = text.lower()
    for hint in ADVANCED_HINTS:
        if hint in lowered:
            return "advanced"
    for hint in INTERMEDIATE_HINTS:
        if hint in lowered:
            return "intermediate"
    for hint in BEGINNER_HINTS:
        if hint in lowered:
            return "beginner"
    return "beginner"  # safe default: don't overestimate a new learner


def extract_interests(text: str, vocabulary: List[str]) -> List[str]:
    """Match any known skill/domain keyword (built from the course catalog
    itself, see recommender.build_vocabulary) that appears in the learner's
    message. Using word-boundary regex avoids partial-word false matches
    (e.g. 'AI' inside 'container')."""
    lowered = text.lower()
    found = []
    for term in vocabulary:
        pattern = r"\b" + re.escape(term.lower()) + r"\b"
        if re.search(pattern, lowered):
            found.append(term)
    return found


def parse_message(text: str, vocabulary: List[str]) -> Tuple[str, List[str], str]:
    """Main entry point used by the /api/chat endpoint.
    Returns (experience_level, interests, goal_text)."""
    level = detect_experience_level(text)
    interests = extract_interests(text, vocabulary)
    goal_text = text.strip()
    return level, interests, goal_text
