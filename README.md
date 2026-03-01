# 🍿 Movie Review Intelligence Platform

An interactive, GPU-accelerated Natural Language Processing (NLP) web application that performs real-time sentiment analysis on movie reviews. 



## 🚀 Overview
This project leverages state-of-the-art Hugging Face Transformer models to instantly classify movie reviews as **POSITIVE** or **NEGATIVE**. It includes a user-friendly frontend built with Streamlit and a set of backend benchmarking scripts designed to process massive datasets (like the 50,000-row IMDB dataset) using GPU acceleration and batched inference.

## ✨ Features
* **Real-Time Web Interface:** A sleek, interactive UI built with Streamlit for on-the-fly sentiment analysis.
* **GPU-Accelerated Inference:** Configured with PyTorch and CUDA to utilize NVIDIA GPUs (e.g., RTX 3050 Ti) for lightning-fast text processing, completely bypassing CPU bottlenecks.
* **High-Volume Benchmarking:** Includes custom Python scripts utilizing `batch_size` processing to evaluate thousands of reviews simultaneously without crashing system memory.
* **State-of-the-Art NLP:** Powered by Hugging Face's `pipeline` architecture for robust, context-aware text classification (capable of detecting complex language structures like sarcasm).

## 🛠️ Technology Stack
* **Language:** Python
* **Frontend:** Streamlit
* **Machine Learning:** Hugging Face Transformers, PyTorch (CUDA 12.6)
* **Data Manipulation:** Pandas
* **Metrics:** scikit-learn

## 💻 Installation & Setup

**1. Clone the repository:**
bash
git clone [https://github.com/hvsnegi/movie-review-ai.git](https://github.com/hvsnegi/movie-review-ai.git)
cd movie-review-ai


**2. Create and activate a virtual environment:**

Bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate


3. Install standard dependencies:

Bash
pip install -r requirements.txt


4. Install PyTorch with CUDA support (Crucial for GPU Acceleration):

Bash
pip install torch torchvision --index-url "[https://download.pytorch.org/whl/cu126](https://download.pytorch.org/whl/cu126)"

🎮 Usage
To launch the interactive web app:

Bash
streamlit run app.py

To run the high-performance benchmark test on a dataset:

Bash
python benchmark.py
(Note: To run the benchmark, ensure you have the imdb_dataset.csv saved in your root directory).
