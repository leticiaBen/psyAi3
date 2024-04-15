import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import joblib
import re

# Download necessary NLTK data
nltk.download('punkt')
nltk.download('stopwords')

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

# Train sentiment model
sentiment_model = MultinomialNB()
sentiment_model.fit(X_train_features, y_train_sentiment)

# Train feeling model
feeling_model = MultinomialNB()
feeling_model.fit(X_train_features, y_train_feeling)

# Save trained models and vectorizer
joblib.dump(sentiment_model, 'sentiment_model.pkl')
joblib.dump(feeling_model, 'feeling_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')

# Get user info
def get_user_info():
    """Prompts user for name/pseudo, sex (optional), and gathers their feelings."""
    name = input("Hi! What's your name or preferred username? ")
    sex = input("Would you like to share your sex (M/F/Prefer not to say)? ")
    feelings = input("Thanks, {}! How are you feeling today? Write freely: ".format(name))
    return name, sex, feelings

# Load trained models and vectorizer
sentiment_model = joblib.load('sentiment_model.pkl')
feeling_model = joblib.load('feeling_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')  # Load the trained vectorizer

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

# Predict sentiment and feeling for user input
def predict_sentiment_feeling(text, sentiment_model, feeling_model, vectorizer):
    """Preprocesses text and predicts sentiment & feeling using trained models."""
    text_processed = preprocess_text(text)
    text_features = vectorizer.transform([text_processed])
    sentiment = sentiment_model.predict(text_features)[0]
    feeling = feeling_model.predict(text_features)[0]
    return sentiment, feeling

# Filter training data based on predicted sentiment and feeling
def filter_dataset(data, predicted_sentiment, predicted_feeling):
    """Filters the training data based on predicted sentiment and feeling."""
    filtered_data = data[(data['Sentiment'] == predicted_sentiment) & (data['Feeling'] == predicted_feeling)]
    return filtered_data

# Calculate and display similarity scores with filtered data
def dice_score(text1, text2):
    """Calculates the dice score for semantic similarity between two texts."""
    text1_lower = text1.lower()
    text1_split = re.findall(r"\w+|[^\w\s]", text1_lower, re.UNICODE)

    text2_lower = text2.lower()
    text2_split = re.findall(r"\w+|[^\w\s]", text2_lower, re.UNICODE)

    intersection = len(set(text1_split).intersection(set(text2_split)))
    union = len(set(text1_split)) + len(set(text2_split))
    dice_coef = (2 * intersection) / union if union else 0  # Handle division by zero
    return round(dice_coef, 2)

# Define the CBT model class
class CBTModel:
    def __init__(self):
        # Initialisation du modèle avec les ressources nécessaires
        pass

    def apply_cbt(self, sentiment):
        if sentiment == 'Negative':
            print("Il semble que vous ayez des pensées négatives. Parlons-en pour essayer de les transformer en pensées positives.")
            print("Quelles sont les pensées négatives qui vous préoccupent en ce moment?")
            user_negative_thoughts = input()

            print("Je comprends. Ces pensées peuvent sembler difficiles, mais nous pouvons essayer de les regarder sous un angle différent.")
            print("Y a-t-il eu des aspects positifs ou des moments encourageants dans cette situation, même s'ils peuvent sembler peu nombreux ou insignifiants?")
            user_counter_evidence = input()

            print("C'est un bon début! Maintenant, essayons de reformuler ces pensées négatives en pensées plus positives et réalistes.")
            print("Pouvez-vous essayer de reformuler vos pensées d'une manière plus positive ou constructive?")
            user_positive_thoughts = input()

            print("Merci d'avoir partagé vos pensées. Rappelez-vous qu'il est normal d'avoir des pensées négatives, mais elles ne définissent pas toute la réalité.")
            print("Essayez de vous concentrer sur ces pensées positives lorsque les pensées négatives surgissent à l'avenir.")
            print("Vous êtes capable de changer votre perspective et de voir les choses sous un angle plus positif!")

        else:
            print("Il semble que vous vous sentiez bien aujourd'hui. Si vous avez besoin de soutien à l'avenir, n'hésitez pas à revenir vers moi.")

    @staticmethod
    def detect_sentiment(text):
        """Detects sentiment (positive, negative, neutral) using VADER sentiment analysis."""
        sid = SentimentIntensityAnalyzer()
        # Get polarity scores for the input text
        sentiment_scores = sid.polarity_scores(text)
        # Determine sentiment based on the compound score
        if sentiment_scores['compound'] >= 0.05:
            return 'Positive'
        elif sentiment_scores['compound'] <= -0.05:
            return 'Negative'
        else:
            return 'Neutral'

# Get user info
name, sex, feelings = get_user_info()

# Predict sentiment and feeling for user input
sentiment, feeling = predict_sentiment_feeling(feelings, sentiment_model, feeling_model, vectorizer)

# Filter training data based on predicted sentiment and feeling
filtered_data = filter_dataset(data.copy(), sentiment, feeling)

# Print results (feel free to customize the output message)
print(f"\nHi {name}, thanks for sharing! I detected a sentiment of '{sentiment}' in your writing.")
print(f"It seems you might be feeling '{feeling}' right now. Is there anything I can help you with?")

# Calculate and display similarity scores with filtered data
if not filtered_data.empty:
    most_similar_text = ""
    highest_dice_score = 0
    for index, row in filtered_data.iterrows():
        text = row['Text']
        dice_coef = dice_score(feelings, text)
        if dice_coef > highest_dice_score:
            highest_dice_score = dice_coef
            most_similar_text = text
            most_similar_concern = row['Concern']  # Access concern column from the row
            most_similar_need = row['Need']  # Access need column from the row

    if most_similar_text:
        print(f"\nHere's the most similar experience from the training data (Dice Score: {highest_dice_score}):")
        print(most_similar_text)

# Prompt the user if they want to try CBT therapy
if input("Would you like to try Cognitive Behavioral Therapy (CBT) to explore your feelings further? (yes/no): ").lower() == 'yes':
    # Integrate CBT model
    cbt_model = CBTModel()
    cbt_model.apply_cbt(sentiment)
else:
    print("That's okay. Feel free to reach out if you change your mind or need further assistance.")
