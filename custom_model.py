import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import time

print("Loading dataset...")
# Load a subset of 10,000 rows to make training fast
df = pd.read_csv("imdb_dataset.csv").sample(10000, random_state=42)

# Step A: Split the data
# We use 80% of the data to train the model, and keep 20% hidden to test it later
X_train, X_test, y_train, y_test = train_test_split(
    df['review'], df['sentiment'], test_size=0.2, random_state=42
)

print("\nTraining the custom model... (This should only take a few seconds)")
start_time = time.time()

# Step B: Convert Text to Numbers (Vectorization)
# We keep the top 5,000 most common words and ignore basic words (stop_words) like "the" or "and"
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step C: Train the Algorithm
# Logistic Regression is a classic algorithm great for binary (Yes/No, Positive/Negative) classification
model = LogisticRegression(max_iter=500)
model.fit(X_train_vec, y_train)

# Step D: Test the Model
predictions = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, predictions)
end_time = time.time()

print("\n--- Results ---")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Training Time: {end_time - start_time:.2f} seconds")

# Let's test it on a brand new, made-up review!
print("\n--- Custom Test ---")
my_review = ["The movie was absolutely dreadful. The acting was wooden and the plot made no sense."]
my_review_vec = vectorizer.transform(my_review)
my_prediction = model.predict(my_review_vec)
print(f"Review: '{my_review[0]}'")
print(f"Model Verdict: {my_prediction[0].upper()}")