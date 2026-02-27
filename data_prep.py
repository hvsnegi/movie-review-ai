import pandas as pd

# 1. Load the dataset
print("Loading dataset...")
df = pd.read_csv("imdb_dataset.csv")

# 2. Basic dataset information
print("\n--- Dataset Info ---")
print(f"Total reviews: {len(df)}")
print(f"Columns: {list(df.columns)}")

# 3. Check the distribution of positive vs negative reviews
print("\n--- Sentiment Breakdown ---")
print(df['sentiment'].value_counts())

# 4. Peek at the first review
print("\n--- First Review Sneak Peek ---")
print(f"Sentiment: {df['sentiment'].iloc[0]}")
print(f"Review Text:\n{df['review'].iloc[0][:500]}...") # Printing just the first 500 characters