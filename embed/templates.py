"""Paraphrase templates and concept banks for synthetic contrastive data.

Splitting templates into their own module keeps `data.py` lean and lets tests
(or alternative data generators) reuse the same concept/template inventory
without pulling in torch.Dataset.
"""

from __future__ import annotations

from typing import Callable, Final, Tuple


# --- Concept bank ---------------------------------------------------------

CONCEPTS: Final[Tuple[str, ...]] = (
    "the weather today",
    "tomorrow's forecast",
    "cooking pasta",
    "baking bread",
    "making coffee",
    "roasting vegetables",
    "grilling salmon",
    "traveling to Japan",
    "visiting Paris",
    "hiking in the Alps",
    "driving to New York",
    "flying to Tokyo",
    "quantum physics",
    "black holes",
    "photosynthesis",
    "evolution",
    "the water cycle",
    "the Roman empire",
    "World War II",
    "the Renaissance",
    "the French Revolution",
    "the moon landing",
    "basketball",
    "soccer",
    "tennis",
    "marathon running",
    "weightlifting",
    "jazz music",
    "classical music",
    "rock music",
    "hip hop",
    "the Beatles",
    "reading novels",
    "science fiction",
    "mystery books",
    "poetry",
    "Shakespeare",
    "Python programming",
    "JavaScript frameworks",
    "SQL databases",
    "machine learning",
    "neural networks",
    "linear algebra",
    "calculus",
    "statistics",
    "number theory",
    "gardening",
    "yoga",
    "meditation",
    "running a startup",
    "investing in stocks",
    "personal finance",
    "budgeting",
    "electric cars",
    "solar panels",
    "climate change",
    "recycling",
    "mental health",
    "sleep hygiene",
    "nutrition",
    "dog training",
    "cat behavior",
)

DATES: Final[Tuple[str, ...]] = (
    "Monday",
    "Tuesday",
    "July 4th",
    "December 25th",
    "last week",
    "yesterday",
    "March 3rd, 1987",
    "October 29, 1929",
    "the year 2000",
    "midnight",
)


# --- Template families ----------------------------------------------------
# Each family is a tuple of functions concept -> utterance. Every pair inside
# a family is a semantic positive.

FACTUAL: Final[Tuple[Callable[[str], str], ...]] = (
    lambda x: f"What is {x}?",
    lambda x: f"Tell me about {x}.",
    lambda x: f"Explain {x}.",
    lambda x: f"Define {x}.",
    lambda x: f"Can you describe {x}?",
    lambda x: f"I want to learn about {x}.",
    lambda x: f"Give me an overview of {x}.",
    lambda x: f"What does {x} mean?",
    lambda x: f"Walk me through {x}.",
)

HOWTO: Final[Tuple[Callable[[str], str], ...]] = (
    lambda x: f"How do I start {x}?",
    lambda x: f"I need help with {x}.",
    lambda x: f"Show me how to get started with {x}.",
    lambda x: f"What's the best way to approach {x}?",
    lambda x: f"Teach me {x}.",
    lambda x: f"Any tips for {x}?",
    lambda x: f"Guide me through {x}.",
    lambda x: f"Where should I begin with {x}?",
)

PRAISE: Final[Tuple[Callable[[str], str], ...]] = (
    lambda x: f"{x} is great.",
    lambda x: f"I love {x}.",
    lambda x: f"{x} is wonderful.",
    lambda x: f"{x} rocks.",
    lambda x: f"I'm a huge fan of {x}.",
    lambda x: f"{x} is the best.",
    lambda x: f"I really enjoy {x}.",
    lambda x: f"{x} is amazing.",
)

VERIFY: Final[Tuple[Callable[[str], str], ...]] = (
    lambda x: f"Is it true that {x} matters?",
    lambda x: f"Tell me if {x} really matters.",
    lambda x: f"Verify that {x} matters.",
    lambda x: f"Confirm whether {x} matters.",
    lambda x: f"Can you check if {x} matters?",
    lambda x: f"Double-check that {x} matters.",
)


def dated_templates(date: str) -> Tuple[Callable[[str], str], ...]:
    """Per-date paraphrase family. Default args freeze the closure over `date`."""
    return (
        lambda x, d=date: f"{x} happened on {d}.",
        lambda x, d=date: f"On {d}, {x} occurred.",
        lambda x, d=date: f"{d}: {x}.",
        lambda x, d=date: f"{x} took place on {d}.",
        lambda x, d=date: f"Back on {d}, {x} happened.",
    )


FAMILIES: Final[Tuple[Tuple[Callable[[str], str], ...], ...]] = (
    FACTUAL,
    HOWTO,
    PRAISE,
    VERIFY,
)
