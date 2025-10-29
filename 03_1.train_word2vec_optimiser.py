# word2vec_optimizer.py
import pandas as pd
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import itertools
import time
from collections import defaultdict

print("="*60)
print("WORD2VEC PARAMETER OPTIMIZATION")
print("="*60)

# Load data
print("Loading data...")
train_df = pd.read_csv('data/emotion_dataset_v5_clean.csv')
tokenized_sentences = [word_tokenize(text) for text in train_df['cleaned_text']]

# Define emotion word sets for evaluation
emotion_words = {
    'happiness': ['happy', 'joy', 'cheerful', 'delighted', 'pleased', 'glad', 'excited', 'thrilled'],
    'sadness': ['sad', 'depressed', 'miserable', 'gloomy', 'melancholy', 'sorrowful', 'unhappy', 'down'],
    'anger': ['angry', 'mad', 'furious', 'rage', 'irritated', 'annoyed', 'frustrated', 'upset'],
    'fear': ['afraid', 'scared', 'terrified', 'frightened', 'worried', 'anxious', 'nervous', 'panic'],
    'love': ['love', 'adore', 'cherish', 'affection', 'fond', 'devoted', 'passionate', 'romantic'],
    'disgust': ['disgusted', 'revolted', 'sickened', 'repulsed', 'nauseated', 'grossed', 'appalled'],
    'surprise': ['surprised', 'shocked', 'amazed', 'astonished', 'stunned', 'bewildered', 'startled'],
    'excitement': ['excited', 'thrilled', 'enthusiastic', 'eager', 'pumped', 'energized', 'animated'],
    'frustration': ['frustrated', 'annoyed', 'irritated', 'exasperated', 'aggravated', 'bothered'],
    'anxiety': ['anxious', 'worried', 'nervous', 'uneasy', 'tense', 'stressed', 'concerned'],
    'gratitude': ['grateful', 'thankful', 'appreciative', 'indebted', 'blessed', 'obliged'],
    'pride': ['proud', 'accomplished', 'satisfied', 'confident', 'triumphant', 'victorious'],
    'relief': ['relieved', 'comforted', 'reassured', 'calm', 'peaceful', 'relaxed'],
    'hope': ['hopeful', 'optimistic', 'confident', 'positive', 'encouraged', 'upbeat'],
    'loneliness': ['lonely', 'isolated', 'alone', 'abandoned', 'deserted', 'forlorn'],
    'guilt': ['guilty', 'ashamed', 'remorseful', 'regretful', 'sorry', 'blameworthy'],
    'disappointment': ['disappointed', 'let down', 'discouraged', 'disheartened', 'disillusioned'],
    'jealousy': ['jealous', 'envious', 'resentful', 'bitter', 'covetous', 'green-eyed'],
    'embarrassment': ['embarrassed', 'ashamed', 'humiliated', 'mortified', 'self-conscious'],
    'confusion': ['confused', 'bewildered', 'puzzled', 'perplexed', 'mystified', 'baffled']
}

# Define parameter ranges to test
param_ranges = {
    'vector_size': [100, 200, 300, 400],
    'window': [3, 5, 7, 10, 15],
    'min_count': [1, 2, 3, 5],
    'epochs': [10, 20, 30, 50]
}

def score_word2vec_quality(model, emotion_words_dict):
    """Score how well the model finds similar words for each emotion"""
    total_score = 0
    emotion_scores = {}
    
    for emotion, target_words in emotion_words_dict.items():
        emotion_score = 0
        
        for target_word in target_words:
            if target_word in model.wv:
                # Get top 10 similar words
                similar_words = model.wv.most_similar(target_word, topn=10)
                similar_word_list = [word for word, score in similar_words]
                
                # Check how many target words from the same emotion are found
                found_words = sum(1 for word in similar_word_list if word in target_words)
                emotion_score += found_words
        
        emotion_scores[emotion] = emotion_score
        total_score += emotion_score
    
    return total_score, emotion_scores

def test_parameters(vector_size, window, min_count, epochs, tokenized_sentences, emotion_words):
    """Test a specific set of parameters"""
    try:
        # Train Word2Vec with these parameters
        model = Word2Vec(
            sentences=tokenized_sentences,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            workers=10,
            sg=1,
            epochs=epochs,
            seed=42
        )
        
        # Score the model
        total_score, emotion_scores = score_word2vec_quality(model, emotion_words)
        
        return {
            'vector_size': vector_size,
            'window': window,
            'min_count': min_count,
            'epochs': epochs,
            'total_score': total_score,
            'emotion_scores': emotion_scores
        }
    except Exception as e:
        print(f"Error with parameters {vector_size}, {window}, {min_count}, {epochs}: {e}")
        return None

# Generate all parameter combinations
print("Generating parameter combinations...")
param_combinations = list(itertools.product(
    param_ranges['vector_size'],
    param_ranges['window'],
    param_ranges['min_count'],
    param_ranges['epochs']
))

print(f"Testing {len(param_combinations)} parameter combinations...")

# Test all combinations
results = []
best_score = 0
best_params = None

start_time = time.time()

for i, (vector_size, window, min_count, epochs) in enumerate(param_combinations):
    print(f"\nTesting combination {i+1}/{len(param_combinations)}: "
          f"vector_size={vector_size}, window={window}, min_count={min_count}, epochs={epochs}")
    
    result = test_parameters(vector_size, window, min_count, epochs, tokenized_sentences, emotion_words)
    
    if result:
        results.append(result)
        
        if result['total_score'] > best_score:
            best_score = result['total_score']
            best_params = result
            print(f"🎉 New best score: {best_score}")
    
    # Show progress
    if (i + 1) % 10 == 0:
        elapsed = time.time() - start_time
        print(f"Progress: {i+1}/{len(param_combinations)} ({elapsed:.1f}s elapsed)")

# Sort results by total score
results.sort(key=lambda x: x['total_score'], reverse=True)

print("\n" + "="*60)
print("OPTIMIZATION RESULTS")
print("="*60)

print(f"\nBest parameters found:")
print(f"  Vector Size: {best_params['vector_size']}")
print(f"  Window: {best_params['window']}")
print(f"  Min Count: {best_params['min_count']}")
print(f"  Epochs: {best_params['epochs']}")
print(f"  Total Score: {best_params['total_score']}")

print(f"\nTop 5 parameter combinations:")
for i, result in enumerate(results[:5]):
    print(f"\n{i+1}. Score: {result['total_score']}")
    print(f"   Vector Size: {result['vector_size']}, Window: {result['window']}")
    print(f"   Min Count: {result['min_count']}, Epochs: {result['epochs']}")

print(f"\nEmotion-specific scores for best parameters:")
for emotion, score in best_params['emotion_scores'].items():
    print(f"  {emotion}: {score}")

# Train final model with best parameters
print(f"\nTraining final model with best parameters...")
final_model = Word2Vec(
    sentences=tokenized_sentences,
    vector_size=best_params['vector_size'],
    window=best_params['window'],
    min_count=best_params['min_count'],
    workers=10,
    sg=1,
    epochs=best_params['epochs'],
    seed=42
)

# Save the optimized model
final_model.save('models/word2vec_optimized.model')
print("Optimized model saved to 'models/word2vec_optimized.model'")

# Test the optimized model
print(f"\nTesting optimized model:")
test_words = ['hate', 'love', 'happy', 'sad', 'angry', 'afraid']
for word in test_words:
    if word in final_model.wv:
        similar = final_model.wv.most_similar(word, topn=5)
        print(f"\nWords similar to '{word}':")
        for similar_word, similarity in similar:
            print(f"  - {similar_word}: {similarity:.3f}")

print(f"\n✅ Optimization complete!")
print(f"Total time: {time.time() - start_time:.1f} seconds")