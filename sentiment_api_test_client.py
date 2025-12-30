"""
Test client for Sentiment Analysis API
File: test_client.py
"""

import requests
import json
from typing import List

class SentimentAPIClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session = requests.Session()
    
    def health_check(self):
        """Check API health status"""
        response = self.session.get(f"{self.base_url}/health")
        return response.json()
    
    def analyze_single(self, text: str):
        """Analyze sentiment of a single text"""
        response = self.session.post(
            f"{self.base_url}/analyze",
            json={"text": text}
        )
        response.raise_for_status()
        return response.json()
    
    def analyze_batch(self, texts: List[str]):
        """Analyze sentiment of multiple texts"""
        response = self.session.post(
            f"{self.base_url}/analyze/batch",
            json={"texts": texts}
        )
        response.raise_for_status()
        return response.json()
    
    def get_model_info(self):
        """Get model information"""
        response = self.session.get(f"{self.base_url}/model/info")
        return response.json()

def main():
    # Initialize client
    client = SentimentAPIClient()
    
    print("=" * 60)
    print("Sentiment Analysis API - Test Client")
    print("=" * 60)
    
    # Health check
    print("\n1. Health Check:")
    health = client.health_check()
    print(json.dumps(health, indent=2))
    
    # Model info
    print("\n2. Model Information:")
    model_info = client.get_model_info()
    print(json.dumps(model_info, indent=2))
    
    # Single text analysis
    print("\n3. Single Text Analysis:")
    test_texts = [
        "I absolutely love this product! It's amazing and works perfectly!",
        "This is the worst experience I've ever had. Terrible service.",
        "The weather is nice today.",
        "Not sure how I feel about this. It's okay I guess."
    ]
    
    for text in test_texts:
        print(f"\nText: '{text}'")
        result = client.analyze_single(text)
        print(f"Sentiment: {result['sentiment']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Scores: {json.dumps(result['scores'], indent=2)}")
    
    # Batch analysis
    print("\n4. Batch Analysis:")
    twitter_samples = [
        "@company Your new update is fantastic! 🎉",
        "Can't believe how bad this app has gotten lately 😡",
        "Just bought the new phone, testing it out",
        "Amazing customer support! They really helped me out 👍",
        "Disappointed with the quality. Expected better."
    ]
    
    batch_result = client.analyze_batch(twitter_samples)
    print(f"\nTotal processed: {batch_result['total_processed']}")
    print(f"Average confidence: {batch_result['average_confidence']:.2%}")
    print("\nResults:")
    for i, result in enumerate(batch_result['results'], 1):
        print(f"\n{i}. Text: '{result['text']}'")
        print(f"   Sentiment: {result['sentiment']} (confidence: {result['confidence']:.2%})")
    
    print("\n" + "=" * 60)
    print("Testing complete!")
    print("=" * 60)

if __name__ == "__main__":
    try:
        main()
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to API. Make sure it's running on http://localhost:8000")
    except Exception as e:
        print(f"Error: {str(e)}")