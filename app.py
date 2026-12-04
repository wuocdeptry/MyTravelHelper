"""MyTravelHelper – Streamlit user interface.

Run locally:   streamlit run app.py
"""
import pandas as pd
import streamlit as st

from travel_nlp import analyze_request, analyze_review
from travel_nlp.config import INTENTS, TOPICS
from travel_nlp.models import get_ner_pipeline, get_sentiment_pipeline, get_zero_shot_pipeline

st.set_page_config(page_title="MyTravelHelper", page_icon="✈️", layout="wide")


@st.cache_resource(show_spinner="Loading models (first run downloads them)...")
def load_models():
    get_sentiment_pipeline(); get_zero_shot_pipeline(); get_ner_pipeline()
    return True


load_models()

st.title("✈️ MyTravelHelper")
st.caption("Travel text analysis with free Hugging Face models running locally (transformers + CPU).")

with st.sidebar:
    st.header("About")
    st.markdown("- **Review analysis**: overall + aspect sentiment, topics\n"
                "- **Request analysis**: intent + entities\n"
                "- **Batch**: upload a CSV of reviews")
    st.markdown("**Intents:** " + ", ".join(INTENTS))
    st.markdown("**Topics:** " + ", ".join(TOPICS))

EMOJI = {"positive": "😊", "neutral": "😐", "negative": "😞"}
tab1, tab2, tab3 = st.tabs(["📝 Review analysis", "💬 Request analysis", "📂 Batch reviews"])

# ------------------------------------------------------------------ reviews
with tab1:
    sample = ("The hotel is in a great location, just a 5 minute walk to the beach. "
              "The staff were very friendly and helpful. However the room was small and the "
              "bathroom was dirty. Breakfast was delicious but the price is too expensive for what you get.")
    review = st.text_area("Enter a travel review", sample, height=150)
    if st.button("Analyze review", type="primary") and review.strip():
        with st.spinner("Analyzing..."):
            r = analyze_review(review)
        o = r["overall"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Overall sentiment", f"{EMOJI[o['label']]} {o['label']}")
        c2.metric("Stars", "⭐" * o["stars"])
        c3.metric("Confidence", f"{o['score']:.0%}")

        st.subheader("Aspect-based sentiment")
        if r["aspects"]:
            df = pd.DataFrame([{"Aspect": a["aspect"], "Sentiment": f"{EMOJI[a['label']]} {a['label']}",
                                "Avg stars": a["avg_stars"], "Evidence": " | ".join(a["evidence"])}
                               for a in r["aspects"]])
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.bar_chart(df.set_index("Aspect")["Avg stars"])
        else:
            st.info("No known aspect (price, service, rooms, food, location) was mentioned.")

        st.subheader("Detected topics")
        if r["topics"]:
            st.write(" ".join(f"`{t['topic']} ({t['score']:.2f})`" for t in r["topics"]))
        else:
            st.info("No topic above the threshold.")

# ------------------------------------------------------------------ requests
with tab2:
    req = st.text_input("Enter your travel request",
                        "I want to book a hotel in Da Nang for 2 adults for 3 nights from 12/20, budget $100")
    if st.button("Analyze request", type="primary") and req.strip():
        with st.spinner("Analyzing..."):
            r = analyze_request(req)
        st.metric("Intent", r["intent"]["intent"], f"{r['intent']['score']:.0%} confidence")
        with st.expander("All intent scores"):
            st.dataframe(pd.DataFrame(r["intent"]["ranking"], columns=["Intent", "Score"]),
                         hide_index=True)
        st.subheader("Entities")
        if r["entities"]:
            st.dataframe(pd.DataFrame(r["entities"]), use_container_width=True, hide_index=True)
        else:
            st.info("No entities found.")

# ------------------------------------------------------------------ batch
with tab3:
    st.write("Upload a CSV with a column named **review**.")
    f = st.file_uploader("CSV file", type="csv")
    if f is not None:
        data = pd.read_csv(f)
        if "review" not in data.columns:
            st.error("The CSV needs a 'review' column.")
        else:
            rows, bar = [], st.progress(0.0)
            texts = data["review"].astype(str).tolist()[:50]
            for i, t in enumerate(texts):
                r = analyze_review(t)
                row = {"review": t, "overall": r["overall"]["label"], "stars": r["overall"]["stars"],
                       "topics": ", ".join(x["topic"] for x in r["topics"])}
                row.update({f"aspect_{a['aspect']}": a["label"] for a in r["aspects"]})
                rows.append(row)
                bar.progress((i + 1) / len(texts))
            out = pd.DataFrame(rows)
            st.dataframe(out, use_container_width=True)
            st.bar_chart(out["overall"].value_counts())
            st.download_button("Download results", out.to_csv(index=False), "results.csv")
