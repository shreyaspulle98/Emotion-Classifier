# 05.evaluate_model.py
# This script provides detailed evaluation of model performance

# Import all necessary libraries
import pandas as pd  # Data tables
import numpy as np  # Numerical operations
from gensim.models import Word2Vec  # Word2Vec model
from nltk.tokenize import word_tokenize  # Text tokenization
from tensorflow import keras  # Deep learning
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score  # Evaluation metrics
import matplotlib.pyplot as plt  # Plotting
import seaborn as sns  # Pretty plots
import pickle  # For loading saved objects

# Display header
print("="*50)
print("MODEL EVALUATION")
print("="*50)

# Load all saved models
print("\nLoading models...")
# Load Word2Vec
w2v_model = Word2Vec.load('models/word2vec_optimized.model')

# Instead of loading the saved model, recreate the architecture
print("Recreating model architecture...")

# Get the number of classes from the label encoder
with open('models/label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

num_classes = len(label_encoder.classes_)
vector_size = w2v_model.wv.vector_size

# Load the full model but skip compilation
classifier = keras.models.load_model('models/best_model.keras', compile=False)
print("✅ Model loaded successfully!")

# Load label encoder
# 'rb' = Read in binary mode
with open('models/label_encoder.pkl', 'rb') as f:
    # pickle.load() = Load Python object from file
    label_encoder = pickle.load(f)

# Get vector size
vector_size = w2v_model.wv.vector_size

# Define sentence to vector function (same as before)
def sentence_to_vector(sentence, model):
    """Convert sentence to vector by averaging word vectors."""
    words = word_tokenize(sentence.lower())
    word_vectors = [model.wv[word] for word in words if word in model.wv]
    if len(word_vectors) == 0:
        return np.zeros(vector_size)
    return np.mean(word_vectors, axis=0)

# Load the full dataset
print("Loading full dataset...")
df = pd.read_csv('data/emotion_dataset_v5_clean.csv')

# Recreate the EXACT same split as training
print("Recreating train/val/test split...")
from sklearn.model_selection import train_test_split

# Same random_state=42 as training script
train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['emotion'])
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df['emotion'])

print(f"✅ Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

# Now use ONLY the test set for evaluation
X_test = np.array([sentence_to_vector(text, w2v_model) for text in test_df['cleaned_text']])
y_test = label_encoder.transform(test_df['emotion'])

# Make predictions on test set
print("Making predictions...")
# .predict() = Make predictions for all test samples
# Returns probabilities for each class
y_pred_probs = classifier.predict(X_test, verbose=0)

# np.argmax() = Get index of maximum value
# axis=1 = Find max along each row (which emotion has highest probability)
y_pred = np.argmax(y_pred_probs, axis=1)

# Calculate overall accuracy
# accuracy_score() = Compare predictions to true labels
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Overall Test Accuracy: {accuracy*100:.2f}%")

# Print detailed classification report
# Shows precision, recall, F1-score for each emotion
print("\n" + "="*50)
print("CLASSIFICATION REPORT")
print("="*50)

# classification_report() = Generate detailed metrics report
# target_names = Names for each class
# digits=3 = Show 3 decimal places
print(classification_report(
    y_test,  # True labels
    y_pred,  # Predicted labels
    target_names=label_encoder.classes_,  # Emotion names
    digits=3  # 3 decimal places
))

# Generate confusion matrix
# Shows which emotions are confused with each other
print("\nGenerating confusion matrix...")

# confusion_matrix() = Create confusion matrix
# Rows = true labels, Columns = predicted labels
cm = confusion_matrix(y_test, y_pred)

# Plot confusion matrix as heatmap
# plt.figure() = Create new figure
plt.figure(figsize=(12, 10))

# sns.heatmap() = Create heatmap visualization
sns.heatmap(
    cm,  # The confusion matrix data
    annot=True,  # Show numbers in cells
    fmt='d',  # Format as integers
    cmap='Blues',  # Color scheme (white to blue)
    xticklabels=label_encoder.classes_,  # X-axis labels (predicted)
    yticklabels=label_encoder.classes_,  # Y-axis labels (true)
    cbar_kws={'label': 'Count'}  # Colorbar label
)

# Add title and labels
plt.title('Confusion Matrix - Emotion Classification', fontsize=16, fontweight='bold', pad=20)
plt.ylabel('True Emotion', fontsize=12)
plt.xlabel('Predicted Emotion', fontsize=12)

# Rotate x-axis labels
# rotation=45 = Rotate 45 degrees
# ha='right' = Horizontal alignment to right
plt.xticks(rotation=45, ha='right')

# Don't rotate y-axis labels
plt.yticks(rotation=0)

# Adjust layout
plt.tight_layout()

# Save figure
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("Confusion matrix saved as 'confusion_matrix.png'")

# Calculate per-class accuracy
print("\n" + "="*50)
print("PER-CLASS PERFORMANCE")
print("="*50)

# For each emotion class
# enumerate() = Get both index and value
for i, emotion in enumerate(label_encoder.classes_):
    # Create mask for this class
    # == = Comparison operator (returns True/False)
    class_mask = y_test == i
    
    # Calculate accuracy for this class only
    # y_test[class_mask] = Only samples of this class
    class_accuracy = accuracy_score(y_test[class_mask], y_pred[class_mask])
    
    # Count samples in this class
    # np.sum() = Count True values in mask
    class_count = np.sum(class_mask)
    
    # Print results with formatting
    # {:15s} = String with 15 characters width
    # {:6.2f} = Float with 6 total characters, 2 decimals
    # {:4d} = Integer with 4 characters width
    print(f"{emotion:15s} - Accuracy: {class_accuracy*100:6.2f}% ({class_count:4d} samples)")

# Error analysis - examine misclassifications
print("\n" + "="*50)
print("ERROR ANALYSIS - Sample Misclassifications")
print("="*50)

# Create copy of test data for analysis
# .copy() = Create independent copy
errors_df = test_df.copy()

# Add predictions to dataframe
errors_df['true_label'] = y_test
errors_df['predicted_label'] = y_pred

# Convert numeric labels back to emotion names
# .inverse_transform() = Convert numbers back to original labels
errors_df['true_emotion'] = label_encoder.inverse_transform(y_test)
errors_df['predicted_emotion'] = label_encoder.inverse_transform(y_pred)

# Mark which predictions are correct
errors_df['correct'] = y_test == y_pred

# Get only misclassified samples
# ~ = NOT operator (inverts True/False)
misclassified = errors_df[~errors_df['correct']]

# Print statistics
print(f"\nTotal misclassifications: {len(misclassified)} / {len(test_df)} ({len(misclassified)/len(test_df)*100:.1f}%)")

# Show 10 example misclassifications
print("\nExample misclassifications:")
print("-" * 100)

# .head(10) = Get first 10 rows
# .iterrows() = Iterate through rows
for i, row in misclassified.head(10).iterrows():
    # [:80] = Get first 80 characters
    print(f"\nText: {row['sentence'][:80]}...")
    print(f"True: {row['true_emotion']:15s} | Predicted: {row['predicted_emotion']:15s}")

# Save all misclassifications to CSV for detailed analysis
misclassified.to_csv('misclassified_samples.csv', index=False)
print(f"\n✅ Full error analysis saved to 'misclassified_samples.csv'")

# Analyze prediction confidence
print("\n" + "="*50)
print("PREDICTION CONFIDENCE")
print("="*50)

# Get maximum probability for each prediction (confidence)
# axis=1 = Maximum along each row
max_probs = np.max(y_pred_probs, axis=1)

# Calculate statistics
print(f"Average confidence: {np.mean(max_probs)*100:.2f}%")
print(f"Min confidence: {np.min(max_probs)*100:.2f}%")
print(f"Max confidence: {np.max(max_probs)*100:.2f}%")

# Plot confidence distribution
plt.figure(figsize=(10, 6))

# .hist() = Create histogram
# bins=50 = Divide data into 50 bins
plt.hist(max_probs, bins=50, color='skyblue', edgecolor='black', alpha=0.7)

# Labels and title
plt.xlabel('Prediction Confidence', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('Distribution of Prediction Confidence', fontsize=14, fontweight='bold')

# Add vertical line at mean
# .axvline() = Add vertical line
# linestyle='--' = Dashed line
plt.axvline(np.mean(max_probs), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(max_probs):.3f}')

# Show legend
plt.legend()

# Add grid
plt.grid(True, alpha=0.3)

# Adjust layout and save
plt.tight_layout()
plt.savefig('confidence_distribution.png', dpi=300, bbox_inches='tight')
print("Confidence distribution saved as 'confidence_distribution.png'")

print("\n✅ Evaluation complete!")