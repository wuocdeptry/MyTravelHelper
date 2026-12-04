"""Analysis functions used by the notebook and the Streamlit app."""
import re

from .config import ASPECTS, INTENTS, TOPICS, TOPIC_THRESHOLD
from .models import get_ner_pipeline, get_sentiment_pipeline, get_zero_shot_pipeline


# ---------------------------------------------------------------- helpers
def split_sentences(text: str):
    parts = re.split(r"(?<=[.!?;])\s+|\n+|,\s+(?:but|nhưng)\s+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def stars_to_label(stars: int) -> str:
    if stars <= 2:
        return "negative"
    if stars == 3:
        return "neutral"
    return "positive"


# ---------------------------------------------------------------- sentiment
def analyze_sentiment(text: str) -> dict:
    """Overall sentiment of a review (1–5 stars -> negative/neutral/positive)."""
    res = get_sentiment_pipeline()(text[:2000], truncation=True)[0]
    stars = int(res["label"].split()[0])
    return {"stars": stars, "label": stars_to_label(stars), "score": round(res["score"], 3)}


def analyze_aspects(text: str) -> list:
    """Aspect-based sentiment: find sentences mentioning each aspect and score them."""
    sentences = split_sentences(text)
    results = []
    for aspect, keywords in ASPECTS.items():
        related = [s for s in sentences if any(k in s.lower() for k in keywords)]
        if not related:
            continue
        preds = get_sentiment_pipeline()(related, truncation=True)
        stars = [int(p["label"].split()[0]) for p in preds]
        avg = sum(stars) / len(stars)
        results.append({
            "aspect": aspect,
            "avg_stars": round(avg, 2),
            "label": stars_to_label(round(avg)),
            "evidence": related,
        })
    return results


# ---------------------------------------------------------------- intent + entities
def classify_intent(text: str, intents=INTENTS) -> dict:
    res = get_zero_shot_pipeline()(text, candidate_labels=intents,
                                   hypothesis_template="The user wants to {}.")
    return {"intent": res["labels"][0], "score": round(res["scores"][0], 3),
            "ranking": list(zip(res["labels"], [round(s, 3) for s in res["scores"]]))}


DATE_RE = re.compile(
    r"\b(\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|today|tomorrow|tonight|next (?:week|month|weekend)|"
    r"this (?:week|weekend)|(?:mon|tues|wednes|thurs|fri|satur|sun)day|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2})\b", re.I)
PEOPLE_RE = re.compile(r"\b(\d+)\s*(people|persons|adults|guests|kids|children|người)\b", re.I)
NIGHTS_RE = re.compile(r"\b(\d+)\s*(nights?|days?|đêm|ngày)\b", re.I)
MONEY_RE = re.compile(r"(\$\s?\d[\d,.]*|\d[\d,.]*\s?(?:usd|vnd|đ|dollars|euros?|€))", re.I)


def extract_entities(text: str) -> list:
    """NER model (locations, organisations, persons) + rules (dates, people, nights, budget)."""
    ents = [{"type": e["entity_group"], "text": e["word"], "score": round(float(e["score"]), 3),
             "source": "model"} for e in get_ner_pipeline()(text)]
    for typ, rx in [("DATE", DATE_RE), ("NUM_PEOPLE", PEOPLE_RE), ("DURATION", NIGHTS_RE),
                    ("BUDGET", MONEY_RE)]:
        for m in rx.finditer(text):
            ents.append({"type": typ, "text": m.group(0), "score": 1.0, "source": "rule"})
    return ents


# ---------------------------------------------------------------- topics
def detect_topics(text: str, topics=TOPICS, threshold=TOPIC_THRESHOLD) -> list:
    res = get_zero_shot_pipeline()(text, candidate_labels=topics, multi_label=True,
                                   hypothesis_template="This review is about {}.")
    return [{"topic": l, "score": round(s, 3)}
            for l, s in zip(res["labels"], res["scores"]) if s >= threshold]


# ---------------------------------------------------------------- full pipeline
def analyze_review(text: str) -> dict:
    return {"overall": analyze_sentiment(text), "aspects": analyze_aspects(text),
            "topics": detect_topics(text)}


def analyze_request(text: str) -> dict:
    return {"intent": classify_intent(text), "entities": extract_entities(text)}
