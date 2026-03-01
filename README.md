# 🍿 Movie Review Intelligence Platform

An interactive, GPU-accelerated Natural Language Processing (NLP) application that performs real-time sentiment analysis using the state-of-the-art **RoBERTa** model.


## 🚀 Overview
This project leverages the `cardiffnlp/twitter-roberta-base-sentiment-latest` model to classify movie reviews into three categories: **Positive**, **Neutral**, and **Negative**. Unlike standard models, this implementation is optimized for nuance and context, capable of detecting subtle sentiments and sarcasm.

## ✨ Key Features
* **Advanced NLP Engine:** Powered by RoBERTa, providing higher accuracy and 3-way sentiment classification (Positive/Neutral/Negative).
* **Hardware Optimized:** Seamlessly detects and utilizes local GPU acceleration (via PyTorch/CUDA) to ensure near-instant inference.
* **Interactive Web App:** A responsive UI built with **Streamlit** for real-time user testing.
* **Scalable Benchmarking:** Includes high-performance scripts designed to process the 50,000-row IMDB dataset using batch-processing techniques to maximize VRAM efficiency.

## 🛠️ Technology Stack
* **Language:** Python 3.x
* **AI Framework:** Hugging Face Transformers
* **Deep Learning:** PyTorch (with CUDA support)
* **Web Framework:** Streamlit
* **Data Science:** Pandas, Scikit-learn

## 💻 Installation & Setup

1. **Clone the repository:**
   bash
   git clone [https://github.com/hvsnegi/movie-review-ai.git](https://github.com/hvsnegi/movie-review-ai.git)
   cd movie-review-ai
2. **Set up Virtual Environment:**

Bash
python -m venv venv
.\venv\Scripts\activate  # Windows

3. **Install Dependencies: **

Bash
pip install -r requirements.txt
pip install torch --index-url [https://download.pytorch.org/whl/cu126](https://download.pytorch.org/whl/cu126)

🎮 How to Run
Launch the Web Interface:
streamlit run app.py


   
