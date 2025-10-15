from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import re
from scipy.sparse import hstack
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize Flask
app = Flask(__name__)
CORS(app)  # Enable CORS for frontend integration

# Initialize VADER
vader_analyzer = SentimentIntensityAnalyzer()

# Load the saved models and configuration
print("Loading models...")
with open('sentiment-model/advanced_sentiment_model.pkl', 'rb') as f:
    ensemble_model = pickle.load(f)

with open('sentiment-model/advanced_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

with open('sentiment-model/advanced_model_config.pkl', 'rb') as f:
    model_config = pickle.load(f)

# Load keywords and feature columns
negative_keywords = model_config['negative_keywords']
positive_keywords = model_config['positive_keywords']
neutral_keywords = model_config['neutral_keywords']
feature_columns = model_config['feature_columns']

print("✅ Models loaded successfully!")
print(f"✅ Loaded {len(negative_keywords)} negative keywords")
print(f"✅ Loaded {len(positive_keywords)} positive keywords")
print(f"✅ Loaded {len(neutral_keywords)} neutral keywords")

# Text preprocessing function
def preprocess_text(text):
    """
    Clean and preprocess text for both English and Tagalog/Taglish
    """
    text = text.lower()
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    # Remove special characters but keep spaces, Filipino characters, and punctuation
    text = re.sub(r'[^a-zA-Z0-9\s\u00C0-\u017F\u1E00-\u1EFF!?.]', ' ', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Feature extraction function
def extract_all_features(processed_text, raw_text):
    """
    Extract comprehensive features from text:
    - VADER scores (for English)
    - Tagalog/Taglish keyword counts
    - Text statistics
    - Punctuation features
    """
    text_lower = processed_text.lower()
    
    # 1. VADER Sentiment Scores
    vader_scores = vader_analyzer.polarity_scores(raw_text)
    vader_compound = vader_scores['compound']
    vader_pos = vader_scores['pos']
    vader_neg = vader_scores['neg']
    vader_neu = vader_scores['neu']
    
    # 2. Tagalog/Taglish Keyword Counts
    # Match keywords in the text (original simple method that worked)
    neg_count = sum(1 for word in negative_keywords if word in text_lower)
    pos_count = sum(1 for word in positive_keywords if word in text_lower)
    neu_count = sum(1 for word in neutral_keywords if word in text_lower)
    
    # 3. Text Statistics
    word_count = len(processed_text.split())
    char_count = len(processed_text)
    avg_word_length = char_count / word_count if word_count > 0 else 0
    
    # 4. Punctuation Features
    exclamation_count = raw_text.count('!')
    question_count = raw_text.count('?')
    uppercase_ratio = sum(1 for c in raw_text if c.isupper()) / len(raw_text) if len(raw_text) > 0 else 0
    
    # 5. Combined Sentiment Indicators
    neg_pos_ratio = neg_count / (pos_count + 1)
    total_sentiment_words = neg_count + pos_count + neu_count
    
    # 6. VADER + Keyword Agreement
    vader_keyword_agreement = 0
    if vader_compound < -0.3 and neg_count > 0:
        vader_keyword_agreement = -1
    elif vader_compound > 0.3 and pos_count > 0:
        vader_keyword_agreement = 1
    
    return {
        'vader_compound': vader_compound,
        'vader_pos': vader_pos,
        'vader_neg': vader_neg,
        'vader_neu': vader_neu,
        'neg_keyword_count': neg_count,
        'pos_keyword_count': pos_count,
        'neu_keyword_count': neu_count,
        'neg_pos_ratio': neg_pos_ratio,
        'total_sentiment_words': total_sentiment_words,
        'word_count': word_count,
        'char_count': char_count,
        'avg_word_length': avg_word_length,
        'exclamation_count': exclamation_count,
        'question_count': question_count,
        'uppercase_ratio': uppercase_ratio,
        'vader_keyword_agreement': vader_keyword_agreement
    }

# API route to handle sentiment prediction
@app.route('/predict', methods=['POST'])
def predict_sentiment():
    """
    Endpoint to predict sentiment from feedback text
    
    Request JSON:
    {
        "feedback": "Your feedback text here"
    }
    
    Response JSON:
    {
        "feedback": "Original text",
        "sentiment": "Satisfied/Neutral/Not Satisfied",
        "confidence": 0.95,
        "probabilities": {
            "Satisfied": 0.95,
            "Neutral": 0.03,
            "Not Satisfied": 0.02
        },
        "analysis": {
            "vader_compound": 0.8,
            "negative_keywords": 0,
            "positive_keywords": 3,
            "exclamations": 2
        }
    }
    """
    try:
        data = request.get_json()
        feedback_text = data.get('feedback', '')

        if not feedback_text:
            return jsonify({'error': 'No feedback text provided'}), 400

        # Preprocess text
        processed = preprocess_text(feedback_text)
        
        # Extract features
        features = extract_all_features(processed, feedback_text)
        features_array = np.array([[features[col] for col in feature_columns]])

        # Transform text with vectorizer
        vectorized = vectorizer.transform([processed])
        
        # Combine TF-IDF with extracted features
        combined = hstack([vectorized, features_array])

        # Predict sentiment
        prediction = ensemble_model.predict(combined)[0]
        probabilities = ensemble_model.predict_proba(combined)[0]
        classes = ensemble_model.classes_
        prob_dict = {str(cls): float(prob) for cls, prob in zip(classes, probabilities)}
        
        # Get confidence (highest probability)
        confidence = float(max(probabilities))

        # Return detailed response
        return jsonify({
            'success': True,
            'feedback': feedback_text,
            'sentiment': str(prediction),
            'confidence': round(confidence, 4),
            'probabilities': prob_dict,
            'analysis': {
                'vader_compound': round(features['vader_compound'], 3),
                'vader_positive': round(features['vader_pos'], 3),
                'vader_negative': round(features['vader_neg'], 3),
                'negative_keywords_found': int(features['neg_keyword_count']),
                'positive_keywords_found': int(features['pos_keyword_count']),
                'neutral_keywords_found': int(features['neu_keyword_count']),
                'exclamation_marks': int(features['exclamation_count']),
                'question_marks': int(features['question_count']),
                'word_count': int(features['word_count'])
            }
        }), 200

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# Health check endpoint
@app.route('/health', methods=['GET'])
def health_check():
    """Check if the API is running"""
    return jsonify({
        'status': 'healthy',
        'message': 'Sentiment Analysis API is running',
        'model': 'Advanced Multilingual Sentiment Analysis',
        'languages': ['English', 'Tagalog', 'Taglish']
    }), 200

# Batch prediction endpoint
@app.route('/predict-batch', methods=['POST'])
def predict_batch():
    """
    Predict sentiment for multiple feedbacks at once
    
    Request JSON:
    {
        "feedbacks": ["feedback 1", "feedback 2", ...]
    }
    """
    try:
        data = request.get_json()
        feedbacks = data.get('feedbacks', [])

        if not feedbacks or not isinstance(feedbacks, list):
            return jsonify({'error': 'Invalid feedbacks list'}), 400

        results = []
        
        for feedback_text in feedbacks:
            if not feedback_text:
                results.append({
                    'feedback': feedback_text,
                    'error': 'Empty feedback'
                })
                continue
            
            # Process each feedback
            processed = preprocess_text(feedback_text)
            features = extract_all_features(processed, feedback_text)
            features_array = np.array([[features[col] for col in feature_columns]])
            
            vectorized = vectorizer.transform([processed])
            combined = hstack([vectorized, features_array])
            
            prediction = ensemble_model.predict(combined)[0]
            probabilities = ensemble_model.predict_proba(combined)[0]
            classes = ensemble_model.classes_
            prob_dict = {str(cls): float(prob) for cls, prob in zip(classes, probabilities)}
            
            results.append({
                'feedback': feedback_text,
                'sentiment': str(prediction),
                'confidence': round(float(max(probabilities)), 4),
                'probabilities': prob_dict
            })

        return jsonify({
            'success': True,
            'total': len(feedbacks),
            'results': results
        }), 200

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# Get model info endpoint
@app.route('/model-info', methods=['GET'])
def model_info():
    """Return information about the model"""
    return jsonify({
        'model_type': 'Ensemble (Random Forest + XGBoost + Logistic Regression)',
        'features': {
            'tfidf_features': vectorizer.max_features,
            'manual_features': len(feature_columns),
            'total_features': vectorizer.max_features + len(feature_columns)
        },
        'keywords': {
            'negative': len(negative_keywords),
            'positive': len(positive_keywords),
            'neutral': len(neutral_keywords)
        },
        'sentiment_classes': list(ensemble_model.classes_),
        'languages_supported': ['English', 'Tagalog', 'Taglish']
    }), 200

# Root endpoint
@app.route('/', methods=['GET'])
def home():
    """API documentation"""
    return jsonify({
        'message': 'Museum Feedback Sentiment Analysis API',
        'version': '2.0',
        'endpoints': {
            '/': 'API documentation (this page)',
            '/health': 'Health check',
            '/predict': 'POST - Predict sentiment for single feedback',
            '/predict-batch': 'POST - Predict sentiment for multiple feedbacks',
            '/model-info': 'GET - Get model information'
        },
        'example_request': {
            'url': '/predict',
            'method': 'POST',
            'body': {
                'feedback': 'Sobrang ganda ng museum! Highly recommended!'
            }
        }
    }), 200

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 SENTIMENT ANALYSIS API STARTING...")
    print("="*70)
    print(f"✅ Model: Advanced Multilingual Ensemble")
    print(f"✅ Languages: English, Tagalog, Taglish")
    print(f"✅ Endpoints: /, /health, /predict, /predict-batch, /model-info")
    print("="*70 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
    app.run(debug=True, host='0.0.0.0', port=5000)