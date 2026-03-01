import streamlit as st
from transformers import pipeline
import torch

# --- Page Setup ---
st.set_page_config(page_title="Movie Review Intelligence", page_icon="🍿")
st.title("🍿 Movie Review Intelligence Platform")
st.write("Analyze the sentiment of movie reviews using a high-accuracy RoBERTa model.")

# --- Logic for GPU ---
device = 0 if torch.cuda.is_available() else -1

# --- Load the Upgraded AI Model ---
@st.cache_resource
def load_model():
    # Switching to a model specialized for sentiment nuance
    return pipeline(
        "sentiment-analysis", 
        model="cardiffnlp/twitter-roberta-base-sentiment-latest", 
        truncation=True, 
        device=device
    )

sentiment_pipeline = load_model()

# Mapping the model's labels to readable text
label_map = {
    "negative": "NEGATIVE",
    "neutral": "NEUTRAL",
    "positive": "POSITIVE"
}

# --- User Interface ---
user_review = st.text_area("Enter your movie review here:", placeholder="The acting was superb but the plot was a bit thin...")

if st.button("Analyze Sentiment"):
    if user_review:
        with st.spinner("Processing..."):
            result = sentiment_pipeline(user_review)[0]
            # RoBERTa returns lowercase labels like 'positive'
            label = label_map.get(result['label'].lower(), result['label'])
            confidence = result['score']
            
            if "POSITIVE" in label:
                st.success(f"Verdict: **{label}** (Confidence: {confidence*100:.1f}%)")
            elif "NEGATIVE" in label:
                st.error(f"Verdict: **{label}** (Confidence: {confidence*100:.1f}%)")
            else:
                st.info(f"Verdict: **{label}** (Confidence: {confidence*100:.1f}%)")
    else:
        st.warning("Please enter a review first!")