import pandas as pd
from transformers import pipeline
from sklearn.metrics import accuracy_score
import time
import torch # We need this to find the GPU!

print("Loading the dataset...")
# To use ALL 50,000 rows, simply delete the .sample() part!
# df = pd.read_csv("imdb_dataset.csv") 
df = pd.read_csv("imdb_dataset.csv").sample(1000, random_state=42)

# Make sure our dataset labels match the AI's output format ('POSITIVE' or 'NEGATIVE')
df['sentiment'] = df['sentiment'].str.upper()

print("\nDownloading and loading the AI model onto the GPU...")
# Force the model onto the GPU so it doesn't choke your CPU
gpu_device = 0 if torch.cuda.is_available() else -1
sentiment_pipeline = pipeline("sentiment-analysis", truncation=True, device=gpu_device)

print("\nAnalyzing reviews with the Transformer...")
start_time = time.time()

# Pass the reviews to the AI
reviews = df['review'].tolist()
results = sentiment_pipeline(reviews)

# Extract the predicted labels from the AI's results dictionary
predictions = [result['label'] for result in results]

end_time = time.time()
accuracy = accuracy_score(df['sentiment'], predictions)

print("\n--- Transformer Results ---")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Time Taken: {end_time - start_time:.2f} seconds")

# Let's test it on a tricky, sarcastic review
sarcastic_review = "Oh brilliant, another superhero movie with zero plot and three hours of explosions. Just what I wanted."
print("\n--- Sarcasm Test ---")
print(f"Review: '{sarcastic_review}'")
print(f"Model Verdict: {sentiment_pipeline(sarcastic_review)[0]['label']}")