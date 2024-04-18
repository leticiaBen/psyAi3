import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
import joblib
import re
from cbt_model import CBTModel  # Import the CBTModel class

nltk.download('punkt')
nltk.download('stopwords')

# Load trained models and vectorizer from traintest.py
sentiment_model = joblib.load('sentiment_model.pkl')
feeling_model = joblib.load('feeling_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# Create an instance of the CBTModel class
cbt_model = CBTModel(sentiment_model, feeling_model, vectorizer)

# Define a function for natural language interaction
def chat():
    print("Hi there! I'm BrainUp, a virtual psychologist. I'm here to help you. You can tell me everything.")
    user_name = input("Before we start, may I know your name? ")
    print(f"Nice to meet you, {user_name}! How are you feeling today? Write freely.")
    # Prompt the user to input their feelings
    user_input = input()

    # Apply CBT therapy based on sentiment and feeling
    cbt_model.apply_cbt(user_input)

    # Ask if the user wants to discuss more or end the conversation
    while True:
        user_response = input(f"{user_name}: Would you like to discuss more or is there anything else on your mind? (Type 'end' to finish): ")
        if user_response.lower() == 'end':
            print("BrainUp: Thank you for sharing with me today. Remember, I'm here whenever you need support.")
            break
        else:
            print("BrainUp: Go ahead, I'm here to listen.")
            user_input = input(f"{user_name}: Write freely: ")
            cbt_model.apply_cbt(user_input)

# Start the conversation
chat()
