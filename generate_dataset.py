"""
Emotion Dataset Generator

WHAT THIS FILE DOES:
- Generates a synthetic dataset of emotion-labeled sentences
- Target: 10 emotions × 10,000 sentences each = 100,000 total sentences
- Uses template-based generation with random word substitution

WHAT'S DONE:
✓ Project structure and skeleton code
✓ Function signatures and documentation
✓ Import statements for required libraries

WHAT'S TODO:
□ SECTION 1: Define your 10 emotions (line 20-23)
□ SECTION 2: Create templates and vocabulary for each emotion (line 29-54)
□ SECTION 3: Implement generate_sentence() function (line 60-75)
□ SECTION 4: Implement generate_dataset() function (line 81-103)
□ SECTION 5: Implement check_dataset_quality() function (line 109-122)
□ SECTION 6: Implement save_dataset() function (line 128-141)
□ MAIN: Implement main() execution flow (line 147-162)

HOW TO USE THIS FILE:
1. Start with SECTION 1 and work your way down sequentially
2. Test each section before moving to the next
3. Run the file: python generate_dataset.py
"""

# =============================================================================
# IMPORTS - All required libraries
# =============================================================================
import random          # For random selection of templates and words
import csv            # For CSV file operations (alternative to pandas)
import pandas as pd   # For DataFrame operations and easy CSV export
from tqdm import tqdm # For progress bars during generation
import os             # For file path operations (needed in save_dataset)


# =============================================================================
# SECTION 1: DEFINE YOUR EMOTIONS
# =============================================================================
# TODO: Replace the empty list with your 10 chosen emotions
# INSTRUCTIONS:
# 1. Choose 10 distinct emotions (e.g., joy, sadness, anger, fear, surprise, etc.)
# 2. Use lowercase, single-word strings for consistency
# 3. These will be used as labels in your dataset
#
# EXAMPLE:
# emotions = ["joy", "sadness", "anger", "fear", "surprise",
#             "disgust", "love", "anxiety", "excitement", "disappointment"]

emotions = [
    # Add your 10 emotions here
    # Example: "joy", "sadness", "anger", etc.
]


# =============================================================================
# SECTION 2: CREATE TEMPLATES AND VOCABULARY
# =============================================================================
# TODO: Create templates and vocabulary dictionaries for sentence generation
#
# INSTRUCTIONS:
# 1. Create a "templates" dictionary with emotion keys
# 2. Each emotion should have a list of 10-20 sentence templates
# 3. Use placeholders in curly braces: {adjective}, {noun}, {verb}, etc.
# 4. Create a "vocabulary" dictionary with words for each emotion and placeholder type
# 5. Aim for 30+ words per category to ensure diversity
#
# TIPS FOR GOOD TEMPLATES:
# - Vary sentence structure (statements, questions, exclamations)
# - Mix first person (I), second person (you), and third person (they)
# - Include different sentence lengths (short and long)
# - Use emotion-appropriate language
#
# EXAMPLE STRUCTURE:
# templates = {
#     "joy": [
#         "I feel so {adjective} about {noun}!",
#         "{pronoun} {verb} incredibly {adjective} today",
#         "What a {adjective} {noun} this is!",
#         "I can't help but feel {adjective} when I think about {noun}",
#         # Add 6-16 more templates per emotion...
#     ],
#     "sadness": [
#         "I feel {adjective} about {noun}",
#         "{noun} makes me feel so {adjective}",
#         # Add more templates for sadness...
#     ],
#     # ... repeat for all 10 emotions
# }
#
# vocabulary = {
#     "joy": {
#         "adjective": ["happy", "excited", "thrilled", "delighted", "cheerful", "joyful",
#                       "ecstatic", "elated", "overjoyed", "pleased", ...],
#         "noun": ["day", "moment", "opportunity", "news", "outcome", "experience",
#                  "achievement", "success", "surprise", "gift", ...],
#         "verb": ["am", "feel", "became", "remain", "stay", ...],
#         "pronoun": ["I", "We", "They", "Everyone", ...],
#         # Add more categories as needed
#     },
#     "sadness": {
#         "adjective": ["sad", "unhappy", "depressed", "down", "blue", "gloomy", ...],
#         "noun": ["situation", "loss", "ending", "goodbye", "failure", ...],
#         # Add more categories...
#     },
#     # ... repeat for all 10 emotions
# }

# TODO: Replace the comments below with your actual dictionaries
# templates = {}
# vocabulary = {}


# =============================================================================
# SECTION 3: SENTENCE GENERATION FUNCTION
# =============================================================================
def generate_sentence(emotion):
    """
    Generate one random sentence for the given emotion.

    WHAT THIS FUNCTION DOES:
    - Takes an emotion as input
    - Randomly selects a template for that emotion
    - Fills placeholders with random words from vocabulary
    - Returns a complete sentence

    Args:
        emotion (str): The emotion to generate a sentence for (e.g., "joy", "sadness")

    Returns:
        str: A generated sentence expressing that emotion

    IMPLEMENTATION STEPS:
    1. Get the list of templates for this emotion from your templates dict
    2. Use random.choice() to select one template
    3. Find all placeholders in the template (text between {})
    4. For each placeholder, get words from vocabulary[emotion][placeholder]
    5. Use random.choice() to select a word for each placeholder
    6. Use .format() or f-string to substitute placeholders with words
    7. Return the completed sentence

    EXAMPLE LOGIC:
    template = random.choice(templates[emotion])
    # If template is "I feel {adjective} about {noun}"
    # Replace {adjective} with random word from vocabulary[emotion]["adjective"]
    # Replace {noun} with random word from vocabulary[emotion]["noun"]
    sentence = template.format(adjective=random.choice(vocabulary[emotion]["adjective"]),
                              noun=random.choice(vocabulary[emotion]["noun"]))
    return sentence
    """
    # TODO: Implement your sentence generation logic here

    pass


# =============================================================================
# SECTION 4: DATASET GENERATION
# =============================================================================
def generate_dataset(emotions, sentences_per_emotion=10000):
    """
    Generate the complete dataset.

    WHAT THIS FUNCTION DOES:
    - Loops through all emotions
    - Generates sentences_per_emotion (default 10,000) for each emotion
    - Returns a pandas DataFrame with all generated data

    Args:
        emotions (list): List of emotion labels (e.g., ["joy", "sadness", ...])
        sentences_per_emotion (int): Number of sentences to generate per emotion (default: 10000)

    Returns:
        pandas.DataFrame: DataFrame with columns 'sentence' and 'emotion'

    IMPLEMENTATION STEPS:
    1. Create an empty list called 'data' to store all sentence-emotion pairs
    2. Loop through each emotion in the emotions list
    3. For each emotion, create an inner loop that runs sentences_per_emotion times
    4. In the inner loop, call generate_sentence(emotion) to create a sentence
    5. Append a dictionary to data: {"sentence": sentence, "emotion": emotion}
    6. Use tqdm to wrap your loops for a progress bar: for emotion in tqdm(emotions, desc="Generating")
    7. After all loops complete, convert the data list to a DataFrame
    8. Return the DataFrame

    EXAMPLE LOGIC:
    data = []
    for emotion in tqdm(emotions, desc="Processing emotions"):
        for i in tqdm(range(sentences_per_emotion), desc=f"Generating {emotion}", leave=False):
            sentence = generate_sentence(emotion)
            data.append({"sentence": sentence, "emotion": emotion})
    return pd.DataFrame(data)
    """
    # TODO: Implement dataset generation here

    data = []

    # Your code here

    return pd.DataFrame(data)


# =============================================================================
# SECTION 5: QUALITY CHECKS
# =============================================================================
def check_dataset_quality(df):
    """
    Perform quality checks on the generated dataset.

    WHAT THIS FUNCTION DOES:
    - Analyzes the dataset for quality issues
    - Prints statistics and sample data
    - Helps identify problems before using the data

    Args:
        df (pandas.DataFrame): The generated dataset with 'sentence' and 'emotion' columns

    IMPLEMENTATION STEPS:
    1. Print total number of rows: len(df)
    2. Check for duplicate sentences: df.duplicated(subset=['sentence']).sum()
    3. Show emotion distribution: df['emotion'].value_counts()
    4. Calculate sentence length statistics:
       - df['sentence'].str.len() for character count
       - df['sentence'].str.split().str.len() for word count
       - Use .describe() to show min, max, mean, etc.
    5. Display 2-3 random samples from each emotion using df[df['emotion']=='joy'].sample(3)

    EXAMPLE LOGIC:
    print(f"Total sentences: {len(df)}")
    print(f"Duplicate sentences: {df.duplicated(subset=['sentence']).sum()}")
    print("\nEmotion distribution:")
    print(df['emotion'].value_counts())
    print("\nSentence length (words):")
    print(df['sentence'].str.split().str.len().describe())
    for emotion in df['emotion'].unique():
        print(f"\n{emotion.upper()} samples:")
        print(df[df['emotion']==emotion].sample(3)['sentence'].tolist())
    """
    # TODO: Implement quality checks here

    pass


# =============================================================================
# SECTION 6: EXPORT FUNCTIONS
# =============================================================================
def save_dataset(df, output_path="data/emotion_dataset.csv"):
    """
    Save the dataset to a CSV file.

    WHAT THIS FUNCTION DOES:
    - Saves the DataFrame to a CSV file
    - Creates the output directory if it doesn't exist
    - Prints a confirmation message

    Args:
        df (pandas.DataFrame): The dataset to save
        output_path (str): Path to save the CSV file (default: "data/emotion_dataset.csv")

    IMPLEMENTATION STEPS:
    1. Import os module (add at top of file if needed)
    2. Extract directory from output_path: os.path.dirname(output_path)
    3. Create directory if it doesn't exist: os.makedirs(directory, exist_ok=True)
    4. Save DataFrame to CSV: df.to_csv(output_path, index=False)
       - index=False prevents adding row numbers to the CSV
    5. Print success message with file path and number of rows saved

    EXAMPLE LOGIC:
    import os
    directory = os.path.dirname(output_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print(f"Total rows: {len(df)}")
    """
    # TODO: Implement saving logic here

    pass


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    """
    Main function to generate and save the dataset.

    WHAT THIS FUNCTION DOES:
    - Orchestrates the entire dataset generation process
    - Calls all the functions in the correct order
    - Prints progress and results

    IMPLEMENTATION STEPS:
    1. Print a welcome message and target dataset size
    2. Call generate_dataset(emotions) to create the data
       - Start with a small number for testing: generate_dataset(emotions, 100)
       - Once working, change to: generate_dataset(emotions, 10000)
    3. Call check_dataset_quality(df) to analyze the data
    4. Remove duplicates if any:
       - original_count = len(df)
       - df = df.drop_duplicates(subset=['sentence'])
       - print how many duplicates were removed
    5. Call save_dataset(df) to save to CSV
    6. Print final statistics (total rows, emotions, file saved)

    EXAMPLE LOGIC:
    print("Starting emotion dataset generation...")
    print(f"Target: {len(emotions)} emotions × 10,000 sentences = {len(emotions) * 10000} total")
    print()

    # Generate dataset (start with 100 for testing, then change to 10000)
    print("Generating sentences...")
    df = generate_dataset(emotions, sentences_per_emotion=100)

    # Check quality
    print("\n" + "="*50)
    print("QUALITY CHECKS")
    print("="*50)
    check_dataset_quality(df)

    # Remove duplicates
    original_count = len(df)
    df = df.drop_duplicates(subset=['sentence'])
    duplicates_removed = original_count - len(df)
    print(f"\nDuplicates removed: {duplicates_removed}")

    # Save to file
    print("\nSaving dataset...")
    save_dataset(df)

    print("\nDataset generation complete!")
    """
    print("Starting emotion dataset generation...")
    print(f"Target: {len(emotions)} emotions × 10,000 sentences = {len(emotions) * 10000} total")
    print()

    # TODO: Implement main execution flow here
    # Remember: Start with 100 sentences per emotion for testing!

    pass


if __name__ == "__main__":
    main()
