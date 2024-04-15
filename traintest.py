import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import nltk
import joblib

nltk.download('punkt')

# Define functions for data pre-processing
def preprocess_text(text):
    # Lowercase text
    text = text.lower()
    # Remove punctuation
    text = ''.join([char for char in text if char.isalnum() or char.isspace()])
    # Remove stop words
    stop_words = set(stopwords.words('english'))
    text_tokens = word_tokenize(text)
    filtered_text = [word for word in text_tokens if word not in stop_words]
    # Join the filtered text
    return ' '.join(filtered_text)

def prepare_data(data):
    # Preprocess text data
    data['Text'] = data['Text'].apply(preprocess_text)
    # Separate features (text) and target variables (sentiment & feeling)
    X = data['Text']
    y_sentiment = data['Sentiment']
    y_feeling = data['Feeling']
    return X, y_sentiment, y_feeling

# Load your corpus data (replace 'data.csv' with your actual file path)
data = pd.read_csv('Dataset_psy_final.csv')

# Preprocess data
X, y_sentiment, y_feeling = prepare_data(data.copy())

# Train-Test Split
X_train, X_test, y_train_sentiment, y_test_sentiment, y_train_feeling, y_test_feeling = train_test_split(X, y_sentiment, y_feeling, test_size=0.2)

# Feature Extraction (TF-IDF)
vectorizer = TfidfVectorizer()
X_train_features = vectorizer.fit_transform(X_train)
X_test_features = vectorizer.transform(X_test)

# Best sentiment pipeline from TPOT
best_sentiment_pipeline = LinearSVC(C=1.0, dual=True, loss='hinge', penalty='l2', tol=0.1)

# Best feeling pipeline from TPOT
best_feeling_pipeline = LinearSVC(C=0.5, dual=True, loss='squared_hinge', penalty='l2', tol=0.1)

# Train sentiment model using best sentiment pipeline
sentiment_model = best_sentiment_pipeline
sentiment_model.fit(X_train_features, y_train_sentiment)

# Train feeling model using best feeling pipeline
feeling_model = best_feeling_pipeline
feeling_model.fit(X_train_features, y_train_feeling)

# Save trained models and vectorizer
joblib.dump(sentiment_model, 'sentiment_model.pkl')
joblib.dump(feeling_model, 'feeling_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')

# Print success message
print("\nBest pipelines from TPOT used successfully!")
