# Customer-Segmentation-Sentiment-Analysis

## **Project Overview**

This project combines **unsupervised machine learning** and **natural language processing (NLP)** to analyze customer behavior and opinions.

* **Customer Segmentation**: Uses **K-Means clustering** to segment customers based on purchase behavior like **Annual Income** and **Spending Score**.
* **Sentiment Analysis**: Uses **TF-IDF and Naive Bayes classifier** to classify movie reviews as **positive or negative**.

This project demonstrates how businesses can gain insights into **what customers do** (behavior) and **what they say** (feedback/opinions).

---

## **Technologies Used**

* **Python**
* **Pandas & NumPy** (data handling)
* **Matplotlib & Seaborn** (visualizations)
* **Scikit-learn** (K-Means, Naive Bayes, TF-IDF)
* **NLTK** (text preprocessing: stopwords, lemmatization)

---

## **Project Structure**

```
Customer_Segmentation_Sentiment_Analysis/
│
├── customer_segmentation_sentiment_analysis.py  # Main Python file
├── README.md                                    # Project description
├── data/                                        # Optional folder for datasets
│   └── IMDB Dataset.csv                         # Movie reviews dataset (optional)
```

---

## **Features**

### 1. Customer Segmentation

* Normalizes customer data.
* Uses **Elbow Method** to determine optimal clusters.
* Segments customers and visualizes clusters in a 2D scatter plot.
* Identifies patterns like high-value and low-value customers.

### 2. Sentiment Analysis

* Cleans and lemmatizes movie reviews.
* Converts text into **TF-IDF vectors**.
* Trains a **Naive Bayes classifier** to predict sentiment.
* Evaluates accuracy using **classification report**.
* Predicts sentiment for new reviews.
