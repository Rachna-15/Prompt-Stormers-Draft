#!/usr/bin/env python3
"""
Test script to verify OpenRouter API connection with z-ai/glm-4.5-air:free model
"""

import os
from openai import OpenAI

# Set up OpenRouter configuration
api_key = os.getenv("OPENAI_API_KEY", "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")  # Replace with your actual OpenRouter API key
base_url = "https://openrouter.ai/api/v1"
model_id = "z-ai/glm-4.5-air:free"

def test_openrouter_connection():
    """Test the OpenRouter API connection"""
    try:
        # Initialize OpenAI client with OpenRouter endpoint
        client = OpenAI(api_key=api_key, base_url=base_url)
        
        # Test with a simple prompt
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "user", "content": "Hello! Can you tell me what you are?"}
            ],
            max_tokens=100,
            temperature=0.7
        )
        
        print("OpenRouter API connection successful!")
        print(f"Model: {model_id}")
        print(f"Response: {response.choices[0].message.content}")
        return True
        
    except Exception as e:
        print(f"OpenRouter API connection failed: {e}")
        print("\nTo fix this issue:")
        print("1. Get your OpenRouter API key from: https://openrouter.ai/keys")
        print("2. Set the OPENAI_API_KEY environment variable")
        print("3. Make sure you have credits in your OpenRouter account")
        return False

if __name__ == "__main__":
    print("Testing OpenRouter API connection...")
    print(f"API Key: {api_key[:10]}..." if api_key != "sk-or-v1-..." else "API Key: Not set")
    print(f"Base URL: {base_url}")
    print(f"Model: {model_id}")
    print("-" * 50)
    
    test_openrouter_connection()
