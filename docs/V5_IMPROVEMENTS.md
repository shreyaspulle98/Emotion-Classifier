# V5 Improvements: Fixing Structural Repetition & Vocabulary Diversity

## Problems in V4 Dataset
```
✗ 93.5% sentences start with "I'm"
✗ 98.6% sentences start with "I'm" or "I"
✗ Only 828 unique words
✗ Top pattern "I'm definitely feeling..." appeared 57 times
✗ Only 348 unique 3-word patterns out of 1,249 sentences
```

## Solutions Implemented in V5

### 1. **Diverse Sentence Structures** (Fixes 93.5% "I'm" problem)

**Added 20+ sentence templates:**
```python
# First person variations
"I feel {emotion} about {context}."
"My {context} makes me feel {emotion}."
"Feeling {emotion} after {context}."

# Past tense
"I felt {emotion} when {context} happened."
"I've been feeling {emotion} since {context}."

# Direct statements
"This {context} is making me {emotion}."
"Everything about {context} feels {emotion}."

# Physical/mental descriptions
"My heart feels {emotion} right now."
"My mind is filled with {emotion} today."

# Questions & conditionals
"Why does {context} make me feel {emotion}?"
"I wish I didn't feel so {emotion}."

# Third person perspective
"Today feels incredibly {emotion} so far."
"Life seems pretty {emotion} right now."
```

### 2. **Pattern Diversity Checker**

**DiversityTracker class:**
```python
class DiversityTracker:
    def __init__(self):
        self.patterns = defaultdict(int)
        self.max_pattern_usage = 3  # Max 3 times per pattern

    def is_too_similar(self, sentence):
        """Reject if pattern used more than 3 times"""
        pattern = get_first_3_words(sentence)
        return self.patterns[pattern] >= 3
```

**Result**: Prevents "I'm definitely feeling..." from appearing 57 times

### 3. **Enhanced Prompts for Variety**

**Old V4 prompt:**
```
Write a CLEAR happiness sentence (5-10 words).
Example: "I'm really happy about this news."
```

**New V5 prompts (12 variants per intensity):**
```
1. "DON'T start with 'I'm'. Be creative. Use varied structure."
2. "Start with: 'Feeling...', 'My day...', 'This...', or 'Everything...'"
3. "Try: past tense, question format, or observation"
4. "Express in context of: work, relationships, daily life"
5. "Use format 'Feeling [emotion] after/because/when...'"
6. "Try 'This [something] makes me feel...' structure"
```

### 4. **Increased Repetition Penalties**

```python
# V4 settings
frequency_penalty=0.6
presence_penalty=0.6
temperature=0.5-0.9

# V5 settings (HIGHER penalties)
frequency_penalty=0.8  # +33% increase
presence_penalty=0.8   # +33% increase
temperature=0.7-1.0    # Higher baseline
top_p=0.9             # More variety
```

### 5. **Contextual Variety**

**Added diverse contexts:**
- Work/career (deadlines, meetings, projects)
- Relationships (conversations, connections)
- Daily activities (routines, events)
- Social situations (gatherings, interactions)
- Achievements (accomplishments, goals)
- Physical sensations (body, mind)

### 6. **System Prompt Improvements**

**V4 system prompt:**
```
Format: "I feel...", "I'm...", "My day...", "Today..."
Style: Natural, conversational
```

**V5 system prompt:**
```
⚠️ CRITICAL: Use VARIED sentence structures:
- DON'T always start with "I'm" or "I feel"
- TRY: "My day...", "Feeling...", "This...", "Everything...",
       "Can't stop...", "Why does...", "I felt...",
       "Been feeling..."
- USE different contexts: work, relationships, events
- BE CREATIVE with structure
```

### 7. **Multi-Attempt Generation**

```python
def generate_sentence(emotion):
    max_attempts = 5
    for attempt in range(max_attempts):
        sentence = generate_from_llm()

        # Check if too similar to existing patterns
        if not diversity_tracker.is_too_similar(sentence):
            return sentence  # Accept

        # Try again with different prompt
        continue
```

### 8. **Live Diversity Tracking**

During generation, tracks and reports:
```
Diversity: 47/100 don't start with "I'm" (47% diverse)
```

---

## Expected Improvements

### Before (V4):
```
✗ "I'm" starts: 93.5%
✗ Vocabulary: 828 words
✗ Patterns: 348 unique (27% unique)
✗ Top pattern: 57 occurrences
```

### After (V5):
```
✓ "I'm" starts: ~40-50% (target)
✓ Vocabulary: 1500-2000+ words (2x increase)
✓ Patterns: 800+ unique (60-70% unique)
✓ Top pattern: <10 occurrences
```

---

## How to Test V5

### Generate small test batch (5 emotions):
```bash
# Edit generate_dataset_v5.py line 31:
SENTENCES_PER_EMOTION = 100

# Edit line 34-39 to use 5 emotions:
emotions = ["happiness", "sadness", "anger", "fear", "excitement"]

# Run:
python3 generate_dataset_v5.py
```

### Then analyze diversity:
```python
import pandas as pd
from collections import Counter

df = pd.read_csv('data/emotion_dataset_v5.csv')

# Check sentence starts
starts = [s.split()[0].lower() for s in df['sentence']]
print(Counter(starts).most_common(10))

# Check patterns
patterns = [' '.join(s.lower().split()[:3]) for s in df['sentence']]
print(f"Unique patterns: {len(set(patterns))}/{len(patterns)}")

# Check vocabulary
words = ' '.join(df['sentence'].str.lower()).split()
print(f"Vocabulary: {len(set(words))} unique words")
```

---

## Additional Recommendations

### 1. **Scale Up Dataset Size**
```python
# For proper classifier training:
SENTENCES_PER_EMOTION = 2500  # 50,000 total
# Cost: ~$6.50
```

### 2. **Add More Contexts** (Future V6)
```python
CONTEXTS = [
    "at work", "with friends", "alone at home",
    "during meeting", "after conversation", "on weekend",
    "about future", "about past", "right now"
]
```

### 3. **Add Sentence Reformulation**
```python
# Generate pairs:
# "I'm really happy" → "My happiness is real"
# "I feel sad" → "Sadness fills my heart"
```

### 4. **Use Data Augmentation**
After generating V5 dataset:
- Synonym replacement
- Back-translation (EN→FR→EN)
- Paraphrasing with GPT

---

## Summary

**V5 fixes the two critical issues:**

1. **Structural Repetition** → 20+ sentence templates + pattern checker
2. **Vocabulary Diversity** → Diverse contexts + higher penalties + varied prompts

**Expected result**:
- More natural, varied dataset
- Better for classifier training
- Reduces overfitting risk
- Still maintains intensity distribution

**Next step**: Test with 5 emotions (500 sentences) to verify improvements before scaling to full 20 emotions.
