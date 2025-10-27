# 02_preprocess_data.py
# This script cleans the text data to prepare it for training

# Import libraries
import pandas as pd  # For data tables
import re  # Regular expressions - for finding patterns in text
import string  # Contains punctuation marks (!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~)
import nltk  # Natural Language Toolkit - for text processing

# Download required NLTK data
# These are data files NLTK needs for tokenization
print("Downloading NLTK data...")
# nltk.download() = Downloads NLTK data files
# 'punkt' = Tokenizer models (for splitting text into words)
# quiet=True = Don't show detailed download messages
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Define preprocessing function
# def = Keyword to define a function
# preprocess_text = Name of our function
# (text) = Input parameter - the text we want to clean
def preprocess_text(text):
    """
    Clean and normalize text.
    This function takes messy text and makes it clean and consistent.
    
    Steps:
    - Convert to lowercase
    - Remove URLs
    - Remove mentions (@username)
    - Remove hashtags (#topic)
    - Remove punctuation
    - Remove extra whitespace
    """
    
    # Check if text is empty (NaN = Not a Number, means missing data)
    # pd.isna() = Returns True if value is missing
    if pd.isna(text):
        return ""  # Return empty string
    
    # Convert to string and lowercase
    # str(text) = Convert to string (in case it's not)
    # .lower() = Convert all letters to lowercase (HELLO → hello)
    text = str(text).lower()
    
    # Remove URLs (web addresses)
    # re.sub() = Regular expression substitution (find and replace)
    # r'http\S+|www\S+|https\S+' = Pattern to find URLs
    #   http\S+ = http followed by non-space characters
    #   | = OR
    #   www\S+ = www followed by non-space characters
    # '' = Replace with empty string (delete it)
    # flags=re.MULTILINE = Work across multiple lines
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove mentions (@username)
    # r'@\w+' = @ symbol followed by word characters
    text = re.sub(r'@\w+', '', text)
    
    # Remove hashtags (#topic)
    # r'#\w+' = # symbol followed by word characters
    text = re.sub(r'#\w+', '', text)
    
    # Remove only harmful punctuation, keep meaningful ones
    # Keep: commas, periods, question marks, exclamation marks, apostrophes
    # Remove: quotes, brackets, symbols that don't add meaning
    harmful_punctuation = '"#$%&()*+-/:;<=>@[\\]^_`{|}~'
    text = text.translate(str.maketrans('', '', harmful_punctuation))
    
    # Remove extra whitespace
    # r'\s+' = One or more whitespace characters (spaces, tabs, newlines)
    # ' ' = Replace with single space
    text = re.sub(r'\s+', ' ', text)
    
    # .strip() = Remove spaces from beginning and end
    text = text.strip()
    
    # return = Send the cleaned text back
    return text

# Load the raw datasets
print("Loading datasets...")
train_df = pd.read_csv('data/emotion_dataset_100k.csv')
val_df = pd.read_csv('data/emotion_dataset_100k.csv')
test_df = pd.read_csv('data/emotion_dataset_100k.csv')

# Apply preprocessing to all texts
print("Preprocessing text...")
# .apply() = Apply a function to every item in a column
# preprocess_text = The function we defined above
train_df['cleaned_text'] = train_df['sentence'].apply(preprocess_text)
val_df['cleaned_text'] = val_df['sentence'].apply(preprocess_text)
test_df['cleaned_text'] = test_df['sentence'].apply(preprocess_text)

# Remove rows where cleaned text is empty
# .str.len() = Get length of each string
# > 0 = Keep only if length is greater than 0
train_df = train_df[train_df['cleaned_text'].str.len() > 0]
val_df = val_df[val_df['cleaned_text'].str.len() > 0]
test_df = test_df[test_df['cleaned_text'].str.len() > 0]

# Show examples of before/after
print("\n" + "="*50)
print("PREPROCESSING EXAMPLES")
print("="*50)

# range(3) = Numbers 0, 1, 2 (first 3 examples)
for i in range(3):
    print(f"\nExample {i+1}:")  # i+1 because we want to show 1, 2, 3 (not 0, 1, 2)
    # .iloc[i] = Get row at position i
    print(f"BEFORE: {train_df.iloc[i]['sentence']}")
    print(f"AFTER:  {train_df.iloc[i]['cleaned_text']}")

# Save cleaned data to new CSV files
print("\nSaving preprocessed data...")
train_df.to_csv('data/emotion_dataset_100k_clean.csv', index=False)
val_df.to_csv('data/emotion_dataset_100k_clean.csv', index=False)
test_df.to_csv('data/emotion_dataset_100k_clean.csv', index=False)

print(f"\n✅ Preprocessing complete!")
print(f"Train samples: {len(train_df)}")
print(f"Validation samples: {len(val_df)}")
print(f"Test samples: {len(test_df)}")