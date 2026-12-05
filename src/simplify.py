"""
src/simplify.py
Text simplification and readability analysis using Hugging Face Transformers
and textstat.
"""

from typing import Dict

from src.utils import clean_text

# Simplification levels with clear prompts and output length limits
SIMPLIFY_LEVELS = {
    "Light": {
        "prompt": "Make this text slightly clearer while keeping most original details:",
        "max_length": 220,
    },
    "Medium": {
        "prompt": "Rewrite this text in simple, clear language so it is easy to read:",
        "max_length": 180,
    },
    "Very Simple": {
        "prompt": "Explain this text using very short sentences and basic everyday words:",
        "max_length": 140,
    },
}

# Cache the loaded pipeline so we don't download/reload the model every time
_SIMPLIFIER_PIPELINE = None


def get_simplifier_pipeline(model_name: str = "google/flan-t5-small"):
    """
    Load a lightweight sequence-to-sequence model for rewriting complex text.
    """
    global _SIMPLIFIER_PIPELINE
    if _SIMPLIFIER_PIPELINE is None:
        from transformers import pipeline

        _SIMPLIFIER_PIPELINE = pipeline("text2text-generation", model=model_name)
    return _SIMPLIFIER_PIPELINE


def simplify_text(
    text: str,
    level: str = "Medium",
    max_length: int = None,
) -> str:
    """
    Rewrite complex text into simpler, easier-to-read language based on
    the chosen simplification level ('Light', 'Medium', or 'Very Simple').
    """
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Please enter or extract some text before simplifying.")

    if level not in SIMPLIFY_LEVELS:
        raise ValueError(
            f"Unsupported simplify level '{level}'. Choose from: {', '.join(SIMPLIFY_LEVELS)}."
        )

    config = SIMPLIFY_LEVELS[level]
    target_length = max_length if max_length is not None else config["max_length"]

    simplifier = get_simplifier_pipeline()
    prompt = f"{config['prompt']}\n{cleaned}"

    result = simplifier(prompt, max_length=target_length, do_sample=False)
    return result[0]["generated_text"].strip()


def get_readability_metrics(text: str) -> Dict[str, float]:
    """
    Measure how easy or difficult a piece of text is to read using textstat.
    - flesch_reading_ease: Higher score (0-100) means easier to read.
    - flesch_kincaid_grade: Approximate US school grade level needed to understand.
    """
    import textstat

    cleaned = clean_text(text)
    if not cleaned:
        return {"flesch_reading_ease": 0.0, "flesch_kincaid_grade": 0.0}

    return {
        "flesch_reading_ease": round(textstat.flesch_reading_ease(cleaned), 2),
        "flesch_kincaid_grade": round(textstat.flesch_kincaid_grade(cleaned), 2),
    }
