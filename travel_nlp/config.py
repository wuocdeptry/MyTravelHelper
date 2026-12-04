"""Central configuration: model names, labels and settings for MyTravelHelper."""

# --- Hugging Face models (all free, run locally on CPU) -----------------------
SENTIMENT_MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"   # 1-5 stars, 6 languages
ZERO_SHOT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"           # zero-shot, 100+ languages
NER_MODEL = "Davlan/bert-base-multilingual-cased-ner-hrl"              # PER/ORG/LOC, 10 languages

ALL_MODELS = {
    "sentiment": SENTIMENT_MODEL,
    "zero-shot-classification": ZERO_SHOT_MODEL,
    "ner": NER_MODEL,
}

# --- Aspect-based sentiment ---------------------------------------------------
# Each aspect has keywords (EN + VI) used to locate the sentences that talk about it.
ASPECTS = {
    "price": ["price", "cost", "expensive", "cheap", "value", "money", "fee", "giá", "đắt", "rẻ", "tiền"],
    "service": ["service", "staff", "reception", "friendly", "rude", "helpful", "waiter",
                "nhân viên", "phục vụ", "dịch vụ", "lễ tân"],
    "rooms": ["room", "bed", "bathroom", "clean", "dirty", "shower", "view", "noisy",
              "phòng", "giường", "sạch", "bẩn", "ồn"],
    "food": ["food", "breakfast", "dinner", "restaurant", "meal", "delicious", "buffet",
             "đồ ăn", "món", "bữa sáng", "nhà hàng", "ngon"],
    "location": ["location", "beach", "center", "near", "far", "walk", "transport",
                 "vị trí", "bãi biển", "gần", "xa", "trung tâm"],
}

# --- Intent classification -----------------------------------------------------
INTENTS = [
    "book a hotel",
    "book a flight",
    "find a restaurant",
    "ask for tourist attractions",
    "ask about weather",
    "cancel a booking",
    "ask about price",
    "general travel question",
]

# --- Topic detection ----------------------------------------------------------
TOPICS = [
    "accommodation", "food and dining", "transportation", "sightseeing",
    "beach and nature", "nightlife", "shopping", "price and value",
    "customer service", "safety and cleanliness",
]

TOPIC_THRESHOLD = 0.5   # multi-label score needed to count a topic as "mentioned"
