# =====================================
# Project: Customer Segmentation + Sentiment Analysis
# Technologies: Python, Pandas, NLTK, Scikit-learn
# =====================================

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

# =====================================
# Part 1: Customer Segmentation (K-Means)
# =====================================

# Sample customer purchase data
data = {
    'CustomerID': range(1, 21),
    'AnnualIncome': [15, 16, 17, 18, 19, 20, 30, 32, 33, 35, 40, 42, 50, 52, 55, 60, 65, 70, 80, 90],
    'SpendingScore': [39, 81, 6, 77, 40, 76, 6, 94, 3, 72, 14, 99, 15, 77, 13, 73, 79, 35, 83, 90]
}
df_customers = pd.DataFrame(data)

# Normalize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_customers[['AnnualIncome', 'SpendingScore']])

# Determine optimal k (Elbow Method)
wcss = []
for k in range(1, 10):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 10), wcss, marker='o')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.title('Elbow Method')
plt.show()

# Apply K-Means
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_customers['Cluster'] = kmeans.fit_predict(X_scaled)

# Visualize clusters
plt.figure(figsize=(8,6))
sns.scatterplot(x=df_customers['AnnualIncome'], y=df_customers['SpendingScore'],
                hue=df_customers['Cluster'], palette='Set1', s=100)
plt.title('Customer Segmentation')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.show()

# =====================================
# Part 2: Sentiment Analysis (Movie Reviews)
# =====================================

# Sample movie reviews data
reviews = pd.DataFrame({
    'Review': [
        "The movie was absolutely wonderful! The acting was great.",
        "I wasted 2 hours of my life. It was boring and dull.",
        "The cinematography was good, but the story was weak.",
        "Absolutely loved the movie, highly recommend!",
        "Worst movie ever. Totally disappointing."
    ],
    'Sentiment': [1, 0, 0, 1, 0]  # 1=Positive, 0=Negative
})

# Preprocess text
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower().split()
    text = [lemmatizer.lemmatize(word) for word in text if word not in stop_words]
    return ' '.join(text)

reviews['Cleaned_Review'] = reviews['Review'].apply(clean_text)

# Feature extraction (TF-IDF)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(reviews['Cleaned_Review'])
y = reviews['Sentiment']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Naive Bayes classifier
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Predict on new reviews
new_reviews = ["I love this movie, it was fantastic!", "Horrible experience, never watch again"]
new_cleaned = [clean_text(r) for r in new_reviews]
X_new = vectorizer.transform(new_cleaned)
predictions = model.predict(X_new)

for review, pred in zip(new_reviews, predictions):
    print(f"Review: {review} -> Sentiment: {'Positive' if pred==1 else 'Negative'}")
