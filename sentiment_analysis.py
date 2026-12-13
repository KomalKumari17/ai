import dotenv
import os
from openai import OpenAI
from transformers import pipeline

dotenv.load_dotenv()

class SentimentAnalyzer:
    def __init__(self):
        self.classifier = pipeline('zero-shot-classification', 'typeform/distilbert-base-uncased-mnli')
        self.messages = [
            {
                'role': 'system',
                'content': "You are a sentiment analyzer. Analyze the sentiment of the user's message and respond with 'Positive', 'Negative', or 'Neutral'."
            },
            {
                'role': 'user',
                'content': "What is the sentiment of this message?"
            },
            {
                'role': 'assistant',
                'content': "Sentiment: Neutral"
            }
        ]

    def analyze_sentiment(self, message):
        labels = ['Positive', 'Negative', 'Neutral']
        response = self.classifier(message, candidate_labels=labels)
        return response

def main():
    analyzer =SentimentAnalyzer()
    user_input = input("Enter a message to analyze sentiment (or 'q' to quit): ")
    while user_input.lower() != 'q':
        sentiment = analyzer.analyze_sentiment(user_input)
        print(f"Sentiment: {sentiment}")
        user_input = input("Enter a message to analyze sentiment (or 'q' to quit): ")
        

if __name__ == "__main__":
    main()
