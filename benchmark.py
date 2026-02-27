import pandas as pd
from transformers import pipeline
from sklearn.metrics import accuracy_score
import time
import torch

print("Loading the FULL 50,000 row dataset...")
# Reading the entire file - no more sampling!
df = pd.read_csv("imdb_dataset.csv")

# Make sure our dataset labels match the AI's output format
df['sentiment'] = df['sentiment'].str.upper()

print("\nLoading the AI model onto the GPU...")
gpu_device = 0 if torch.cuda.is_available() else -1
sentiment_pipeline = pipeline("sentiment-analysis", truncation=True, device=gpu_device)

print("\nAnalyzing 50,000 reviews... (This is heavy lifting, give it a few minutes!)")
start_time = time.time()

# Pass the reviews to the AI using BATCHING to prevent memory crashes
reviews = df['review'].tolist()
results = sentiment_pipeline(reviews, batch_size=64)

# Extract the predicted labels
predictions = [result['label'] for result in results]

end_time = time.time()
accuracy = accuracy_score(df['sentiment'], predictions)

print("\n--- Final Transformer Results ---")
print(f"Total Reviews Processed: {len(df)}")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Time Taken: {end_time - start_time:.2f} seconds")