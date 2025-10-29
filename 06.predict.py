# 06_predict.py
# This script uses the trained model to predict emotions for new text

# Import libraries
import pandas as pd  # Data tables
import numpy as np  # Numerical operations
from gensim.models import Word2Vec  # Word2Vec
from nltk.tokenize import word_tokenize  # Tokenization
from tensorflow import keras  # Neural network
import pickle  # For loading saved objects
import re  # Regular expressions
import string  # Punctuation

# Load all models at startup
print("Loading models...")

# Load Word2Vec model
w2v_model = Word2Vec.load('models/word2vec_optimized.model')

# Load neural network classifier
classifier = keras.models.load_model('models/best_model.keras', compile=False)

# Load label encoder
with open('models/label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

# Get vector size
vector_size = w2v_model.wv.vector_size

print("✅ Models loaded successfully!\n")

# Define preprocessing function
def preprocess_text(text):
    """Clean text the same way we did during training."""
    # Check if text is empty
    if pd.isna(text):
        return ""
    
    # Convert to string and lowercase
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove mentions and hashtags
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    
    # Remove only harmful punctuation, keep meaningful ones
    # Keep: commas, periods, question marks, exclamation marks, apostrophes
    harmful_punctuation = '"#$%&()*+-/:;<=>@[\\]^_`{|}~'
    text = text.translate(str.maketrans('', '', harmful_punctuation))
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Define sentence to vector function
def sentence_to_vector(sentence):
    """Convert sentence to vector."""
    # Tokenize
    words = word_tokenize(sentence.lower())
    
    # Get vectors for words in vocabulary
    word_vectors = [w2v_model.wv[word] for word in words if word in w2v_model.wv]
    
    # Return zero vector if no words found
    if len(word_vectors) == 0:
        return np.zeros(vector_size)
    
    # Return average of word vectors
    return np.mean(word_vectors, axis=0)

# Define prediction function
def predict_emotion(sentence, top_k=3):
    """
    Predict emotion for a sentence.
    
    Parameters:
    - sentence: Text to analyze
    - top_k: Number of top predictions to return
    
    Returns:
    - List of (emotion, confidence) tuples
    """
    
    # Preprocess the text
    cleaned = preprocess_text(sentence)
    
    # Check if text is empty after preprocessing
    if len(cleaned) == 0:
        return [("Unable to process", 0.0)]
    
    # Convert to vector
    # .reshape(1, -1) = Convert to 2D array with 1 row
    # (Neural network expects batch of samples, not single sample)
    vector = sentence_to_vector(cleaned).reshape(1, -1)
    
    # Make prediction
    # .predict() = Get probabilities for each class
    # verbose=0 = Don't print anything
    # [0] = Get first (and only) result from batch
    probs = classifier.predict(vector, verbose=0)[0]
    
    # Get indices of top-k predictions
    # np.argsort() = Sort and return indices
    # [-top_k:] = Get last k elements (highest values)
    # [::-1] = Reverse order (highest to lowest)
    top_indices = np.argsort(probs)[-top_k:][::-1]
    
    # Build results list
    results = []
    for idx in top_indices:
        # Get emotion name for this index
        emotion = label_encoder.inverse_transform([idx])[0]
        
        # Get confidence (probability)
        confidence = probs[idx]
        
        # Add to results
        # Tuple = (emotion, confidence)
        results.append((emotion, confidence))
    
    return results

# Example sentences to demonstrate
test_sentences = [
    "I'm so happy today! Everything is going great!",
    "This is the worst day ever. I can't believe this happened.",
    "I'm feeling really anxious about the upcoming exam.",
    "I love spending time with my family on weekends.",
    "Why does this always happen to me? I'm so frustrated!",
    "The sunset was absolutely beautiful tonight.",
    "I miss my old friends from high school.",
    "Congratulations on your new job! That's amazing!",
    "I'm not sure how I feel about this situation.",
    "This movie was incredibly boring and disappointing.",
]

# Print header
print("="*70)
print("EMOTION PREDICTION EXAMPLES")
print("="*70)

# Process each example sentence
# enumerate() = Get both index and sentence
# Start counting from 1 instead of 0
for i, sentence in enumerate(test_sentences, 1):
    # Print sentence with number
    print(f"\n{i}. Sentence: \"{sentence}\"")
    print("-" * 70)
    
    # Get predictions (top 3)
    predictions = predict_emotion(sentence, top_k=3)
    
    # Print predictions
    print("Predictions:")
    
    # For each emotion and confidence
    for emotion, confidence in predictions:
        # Create visual bar
        # int(confidence * 30) = Convert confidence to bar length
        # "█" = Block character for bar
        # * = Repeat character
        bar = "█" * int(confidence * 30)
        
        # Print formatted result
        # {:15s} = Emotion name with 15 character width
        # {:5.1f} = Confidence with 5 total chars, 1 decimal
        # % = Percent sign
        print(f"   {emotion:15s} {confidence*100:5.1f}% {bar}")

# Interactive mode
# Allows user to type their own sentences
print("\n" + "="*70)
print("INTERACTIVE MODE")
print("="*70)
print("Enter your own sentences to predict emotions!")
print("(Type 'quit' to exit)\n")

# Infinite loop - runs until user types 'quit'
while True:
    # input() = Get user input from keyboard
    # .strip() = Remove leading/trailing spaces
    user_input = input("Enter text: ").strip()
    
    # Check if user wants to quit
    # .lower() = Convert to lowercase for comparison
    if user_input.lower() in ['quit', 'exit', 'q']:
        print("Goodbye!")
        break  # Exit the loop
    
    # Check if input is empty
    if not user_input:
        print("Please enter some text.\n")
        continue  # Skip to next iteration
    
    # Get predictions for user input
    predictions = predict_emotion(user_input, top_k=3)
    
    # Print results
    print("\nPredicted emotions:")
    for emotion, confidence in predictions:
        # Create visual bar
        bar = "█" * int(confidence * 30)
        # Print result
        print(f"   {emotion:15s} {confidence*100:5.1f}% {bar}")
    
    # Blank line for readability
    print()