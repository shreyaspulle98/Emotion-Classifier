#!/usr/bin/env python3
# 04_train_classifier.py
# This script converts sentences to vectors and trains a neural network classifier

# Import libraries
import pandas as pd  # For data tables
import numpy as np  # For numerical operations and arrays
from gensim.models import Word2Vec  # To load our trained Word2Vec model
from nltk.tokenize import word_tokenize  # For splitting text into words
from tensorflow import keras  # Deep learning library
from tensorflow.keras import layers  # Neural network layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint  # Training callbacks
from sklearn.preprocessing import LabelEncoder  # For encoding emotion labels as numbers
from sklearn.model_selection import train_test_split  # For splitting data
import matplotlib.pyplot as plt  # For creating charts
import pickle  # For saving Python objects to files
from tqdm import tqdm  # For progress bars
import os  # For file operations

# Display header
print("="*50)
print("TRAINING EMOTION CLASSIFIER")
print("="*50)

# Debug: Test if we can print
print("DEBUG: Script started successfully!")
print("DEBUG: About to load dataset...")

# Load the dataset
print("\n[1/9] Loading dataset...")
df = pd.read_csv('data/emotion_dataset_v5_clean.csv')
print(f"✅ Loaded {len(df)} samples")

# Using full dataset for training
print(f"✅ Using full dataset: {len(df)} samples")
print("    (To use smaller dataset for testing, add: df = df.sample(n=10000, random_state=42))")

# Split into train/val/test
print("\n[2/9] Splitting data (80/10/10)...")
train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['emotion'])
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df['emotion'])
print(f"✅ Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

# Load the trained Word2Vec model
print("\n[3/9] Loading Word2Vec model...")
w2v_model = Word2Vec.load('models/word2vec_optimized.model')
vector_size = w2v_model.wv.vector_size
print(f"✅ Loaded! Vector size: {vector_size}")

# Define function to convert a sentence to a vector
def sentence_to_vector(sentence, model):
    """Convert a sentence to a vector by averaging word vectors."""
    words = word_tokenize(sentence.lower())
    word_vectors = [model.wv[word] for word in words if word in model.wv]
    if len(word_vectors) == 0:
        return np.zeros(vector_size)
    return np.mean(word_vectors, axis=0)

# Convert sentences to vectors WITH PROGRESS BARS
print("\n[4/9] Converting sentences to vectors...")
print("⏳ This is the slow part - watch the progress bars!\n")

# Training data
print("Converting training data...")
X_train = []
for text in tqdm(train_df['cleaned_text'], desc="Train", unit=" sentences"):
    X_train.append(sentence_to_vector(text, w2v_model))
X_train = np.array(X_train)

# Validation data
print("Converting validation data...")
X_val = []
for text in tqdm(val_df['cleaned_text'], desc="Val  ", unit=" sentences"):
    X_val.append(sentence_to_vector(text, w2v_model))
X_val = np.array(X_val)

# Test data
print("Converting test data...")
X_test = []
for text in tqdm(test_df['cleaned_text'], desc="Test ", unit=" sentences"):
    X_test.append(sentence_to_vector(text, w2v_model))
X_test = np.array(X_test)

print(f"\n✅ Conversion complete!")
print(f"   X_train: {X_train.shape}")
print(f"   X_val: {X_val.shape}")
print(f"   X_test: {X_test.shape}")

# Encode labels
print("\n[5/9] Encoding emotion labels...")
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(train_df['emotion'])
y_val = label_encoder.transform(val_df['emotion'])
y_test = label_encoder.transform(test_df['emotion'])

num_classes = len(label_encoder.classes_)
print(f"✅ {num_classes} classes: {list(label_encoder.classes_)}")

# One-hot encoding
y_train_cat = keras.utils.to_categorical(y_train, num_classes)
y_val_cat = keras.utils.to_categorical(y_val, num_classes)
y_test_cat = keras.utils.to_categorical(y_test, num_classes)

# Save label encoder
with open('models/label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)
print("✅ Label encoder saved")

# Build neural network
print("\n[6/9] Building neural network...")
model = keras.Sequential([
    layers.Input(shape=(vector_size,)),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax')
], name='EmotionClassifier')

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("✅ Model architecture:")
model.summary()

# Set up callbacks
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    'models/best_model.keras',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1,
    save_format='keras'
)

# Train the model
print("\n[7/9] Training model...")
print("⏳ Training will take 3-5 minutes with 10k samples")
print("    Watch accuracy improve each epoch!\n")

history = model.fit(
    X_train,
    y_train_cat,
    validation_data=(X_val, y_val_cat),
    epochs=50,
    batch_size=32,
    callbacks=[early_stop],  # Removed checkpoint - will save at end
    verbose=1
)

# Create plots
print("\n[8/9] Creating training history plots...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
axes[0].set_title('Model Accuracy Over Time', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
axes[1].set_title('Model Loss Over Time', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("✅ Saved: training_history.png")

# Evaluate
print("\n[9/9] Evaluating on test set...")
test_loss, test_accuracy = model.evaluate(X_test, y_test_cat, verbose=0)

print("\n" + "="*50)
print("FINAL RESULTS")
print("="*50)
print(f"✅ Test Accuracy: {test_accuracy*100:.2f}%")
print(f"✅ Test Loss: {test_loss:.4f}")

# Save models
print("\nSaving models...")
model.save('models/best_model.keras')
print("✅ Saved: models/best_model.keras")
model.save('models/final_model.keras')
print("✅ Saved: models/final_model.keras")

print("\n🎉 Training complete! All models saved.")
print("\n💡 To use smaller dataset for testing, add: df = df.sample(n=10000, random_state=42)")