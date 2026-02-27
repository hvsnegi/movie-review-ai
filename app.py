import streamlit as st
from transformers import pipeline
import torch # We need torch to check for the GPU

# --- Page Setup ---
st.set_page_config(page_title="Movie Review Intelligence", page_icon="🍿")
st.title("🍿 Movie Review Intelligence Platform")
st.write("Type a movie review below to see if the AI thinks it is Positive or Negative!")

# --- Check for GPU ---
# If a compatible NVIDIA GPU is found, we set device=0. Otherwise, device=-1 keeps it on the CPU.
gpu_device = 0 if torch.cuda.is_available() else -1

# --- Load the AI Model ---
@st.cache_resource
def load_model():
    # We pass the device parameter here
    return pipeline("sentiment-analysis", truncation=True, device=gpu_device)

sentiment_pipeline = load_model()


# --- User Interface ---
user_review = st.text_area("Enter your movie review here:", placeholder="e.g., The cinematography was stunning, but the dialogue was flat.")

if st.button("Analyze Sentiment"):
    if user_review:
        with st.spinner("Analyzing..."):
            # Run the AI
            result = sentiment_pipeline(user_review)[0]
            label = result['label']
            confidence = result['score']
            
            # Display the results visually
            if label == "POSITIVE":
                st.success(f"Verdict: **{label}** (Confidence: {confidence*100:.1f}%)")
            else:
                st.error(f"Verdict: **{label}** (Confidence: {confidence*100:.1f}%)")
    else:
        st.warning("Please enter a review first!")