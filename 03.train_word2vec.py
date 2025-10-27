# 03_train_word2vec.py
import pandas as pd
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import time

print("="*50)
print("TRAINING WORD2VEC MODEL")
print("="*50)

# Load cleaned training data
train_df = pd.read_csv('data/emotion_dataset_100k_clean.csv')

print(f"\nLoading {len(train_df)} training samples...")

# Tokenize all sentences (split into words) using NLTK
print("Tokenizing sentences...")
start_time = time.time()
tokenized_sentences = [word_tokenize(text) for text in train_df['cleaned_text']]
print(f"Tokenization complete in {time.time() - start_time:.2f} seconds")

# Calculate vocabulary size
vocabulary = set(word for sentence in tokenized_sentences for word in sentence)
print(f"Vocabulary size: {len(vocabulary)} unique words")

# Show example tokenized sentence
print(f"\nExample tokenized sentence:")
print(f"Original: {train_df.iloc[0]['cleaned_text']}")
print(f"Tokens: {tokenized_sentences[0]}")

# Train Word2Vec model
print("\nTraining Word2Vec...")
print("Hyperparameters:")
print("  - Vector size: 200")
print("  - Window size: 5")
print("  - Min count: 2")
print("  - Workers: 10")
print("  - Algorithm: Skip-gram (sg=1)")
print("  - Epochs: 20")

start_time = time.time()
w2v_model = Word2Vec(
    sentences=tokenized_sentences,
    vector_size=200,        # Each word becomes a 200-dimensional vector
    window=5,              # Look 5 words left and right for context
    min_count=2,            # Ignore words appearing less than 2 times
    workers=10,             # Use 10 CPU cores for training
    sg=1,                   # 0 = CBOW, 1 = Skip-gram
    epochs=20,              # Train for 20 iterations
    seed=42                 # For reproducibility
)

training_time = time.time() - start_time
print(f"\n✅ Training complete in {training_time:.2f} seconds!")

# Save the model
w2v_model.save('models/word2vec.model')
print("Model saved to 'models/word2vec.model'")

# Test the embeddings
print("\n" + "="*50)
print("TESTING WORD EMBEDDINGS")
print("="*50)

test_words = ['happy', 'sad', 'angry', 'love', 'hate']
for word in test_words:
    if word in w2v_model.wv:
        similar = w2v_model.wv.most_similar(word, topn=5)
        print(f"\nWords similar to '{word}':")
        for similar_word, similarity in similar:
            print(f"  - {similar_word}: {similarity:.3f}")
    else:
        print(f"\n'{word}' not in vocabulary")

# Show model info
print("\n" + "="*50)
print("MODEL INFORMATION")
print("="*50)
print(f"Vocabulary size: {len(w2v_model.wv)}")
print(f"Vector dimensions: {w2v_model.wv.vector_size}")
print(f"Example vector for 'happy': {w2v_model.wv['happy'][:10]}... (showing first 10 dims)")

print("\n✅ Word2Vec training complete!")