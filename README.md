# Emotion Dataset Generator

<!-- PROJECT STATUS: Setup complete, ready for implementation -->
<!-- WHAT'S DONE: Project structure, skeleton code, documentation -->
<!-- WHAT'S TODO: Implement the actual sentence generation logic -->

A project for generating synthetic emotion-labeled text data for machine learning tasks.

## Project Overview

This project generates a synthetic dataset of approximately **100,000 sentences** labeled with **10 different emotions**. Each emotion will have roughly **10,000 sentence examples**, creating a balanced dataset suitable for emotion classification tasks.

## Emotions to Include

You'll need to define 10 emotions. Some suggestions:
- Joy / Happiness
- Sadness
- Anger
- Fear
- Surprise
- Disgust
- Love
- Anxiety
- Excitement
- Disappointment

## Project Goals

1. **Define emotion templates**: Create sentence patterns/templates for each emotion
2. **Build vocabulary lists**: Create word banks (nouns, verbs, adjectives, etc.) that fit each emotion
3. **Generate random sentences**: Use loops and randomization to create diverse sentences
4. **Label the data**: Associate each sentence with its emotion label
5. **Export the dataset**: Save to CSV or JSON format for later use in ML models

## Project Structure

```
Emotion Dataset Generator/
├── README.md                    # This file
├── generate_dataset.py          # Main script for generating sentences
├── requirements.txt             # Python dependencies
├── .gitignore                  # Git ignore rules
└── data/                       # Output directory for generated datasets
    └── emotion_dataset.csv     # Final generated dataset
```

## How It Works

### 1. **Sentence Generation Strategy**

You have several approaches:

**Option A: Template-based Generation**
- Create sentence templates with placeholders
- Example: "I feel {adjective} when {event}"
- Randomly fill placeholders with emotion-appropriate words

**Option B: Grammar-based Generation**
- Define sentence structures (Subject + Verb + Object, etc.)
- Create vocabulary for each part of speech
- Randomly combine following grammar rules

**Option C: Hybrid Approach**
- Mix templates with random word substitution
- Vary sentence length and complexity

### 2. **Ensuring Diversity**

To avoid repetitive sentences:
- Use large vocabulary lists (50+ words per category)
- Create multiple templates per emotion (10+ templates)
- Add randomization for sentence structure
- Include optional phrases/modifiers
- Vary punctuation and intensity

### 3. **Data Structure**

Your dataset should have at least:
- `sentence`: The generated text
- `emotion`: The emotion label
- Optional: `confidence`, `template_id`, etc.

Example CSV format:
```csv
sentence,emotion
"I am so happy about this wonderful day",joy
"This makes me really angry and frustrated",anger
"I feel scared and worried about the future",fear
```

## Dependencies Needed

**Core:**
- `random` (built-in) - For randomization
- `csv` or `pandas` - For saving data

**Optional but Recommended:**
- `pandas` - Easier data manipulation and export
- `numpy` - Advanced random sampling
- `tqdm` - Progress bars for generation loops
- `nltk` or `spacy` - If you want to validate grammar

## Implementation Steps

<!-- TODO: Follow these steps in order to implement your dataset generator -->

### Step 1: Define Your Emotions
<!-- TODO: Add your 10 chosen emotions to the emotions list in generate_dataset.py -->
```python
# Define a list or dictionary of emotions
emotions = [...]
```

### Step 2: Create Vocabulary/Templates
<!-- TODO: In SECTION 2 of generate_dataset.py, create templates and vocabulary dictionaries -->
```python
# For each emotion, define:
# - Sentence templates
# - Vocabulary lists (adjectives, verbs, nouns, etc.)
# - Emotion-specific words
```

### Step 3: Build Generation Function
<!-- TODO: In SECTION 3, implement the generate_sentence() function -->
```python
# Function to generate one sentence for a given emotion
def generate_sentence(emotion):
    # Your logic here
    return sentence
```

### Step 4: Generate Dataset
<!-- TODO: In SECTION 4, implement the generate_dataset() function -->
```python
# Loop through each emotion
# Generate 10,000 sentences per emotion
# Store in a data structure
```

### Step 5: Export Data
<!-- TODO: In SECTION 6, implement the save_dataset() function -->
```python
# Save to CSV or JSON
# Include validation checks
```

## Tips for Success

1. **Start Small**: Test with 100 sentences per emotion first
2. **Check for Duplicates**: Use sets to ensure uniqueness
3. **Validate Quality**: Manually review samples from each emotion
4. **Balance the Dataset**: Ensure equal distribution across emotions
5. **Add Variety**: Mix short and long sentences
6. **Consider Edge Cases**: Handle punctuation, capitalization consistently

## Next Steps After Generation

Once you have your dataset:
1. **Exploratory Data Analysis**: Analyze sentence length, word frequency, etc.
2. **Train a Classifier**: Use the data to train an emotion classification model
3. **Evaluate Quality**: Test if real emotions can be classified correctly
4. **Augment if Needed**: Generate more data for underperforming emotions

## Advanced Ideas

- Use **n-grams** for more natural patterns
- Implement **context-aware generation** (previous sentence influences next)
- Add **intensity levels** (e.g., "slightly happy" vs "extremely happy")
- Include **mixed emotions** (e.g., "bittersweet")
- Use **LLMs** (like GPT) to generate more realistic sentences

## Quality Checks

Before using your dataset:
- ✅ No duplicate sentences
- ✅ Balanced emotion distribution (~10k each)
- ✅ Sentences are grammatically reasonable
- ✅ Sentences clearly express the labeled emotion
- ✅ Sufficient vocabulary diversity

Good luck building your dataset! 🎯
