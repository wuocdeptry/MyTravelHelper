"""Loading Hugging Face pipelines (cached so each model loads once)."""
from functools import lru_cache

from transformers import pipeline

from .config import NER_MODEL, SENTIMENT_MODEL, ZERO_SHOT_MODEL

DEVICE = -1  # CPU


@lru_cache(maxsize=None)
def get_sentiment_pipeline():
    return pipeline("sentiment-analysis", model=SENTIMENT_MODEL, device=DEVICE)


@lru_cache(maxsize=None)
def get_zero_shot_pipeline():
    return pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL, device=DEVICE)


@lru_cache(maxsize=None)
def get_ner_pipeline():
    return pipeline("ner", model=NER_MODEL, aggregation_strategy="simple", device=DEVICE)
