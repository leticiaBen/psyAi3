from nltk.sentiment.vader import SentimentIntensityAnalyzer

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
