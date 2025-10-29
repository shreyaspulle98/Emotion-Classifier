# Dataset Improvement Plan

## Problems Identified

1. **Too Literary/Poetic**: Sentences are overly flowery and unnatural
   - Example: "Her joy was a swarm of starlings..."
   - Should be: "I'm so happy I could cry!"

2. **Repetitive Structures**:
   - Too many "As..." starts
   - Overuse of "warm sunlight," "golden glow," "spreading through chest"

3. **Not Conversational**: Need more casual, authentic language
   - Less: "A warmth spread through my chest..."
   - More: "Dude, I'm literally so excited right now!"

4. **Length Issues**: Some sentences are too complex/long

---

## Improvement Strategy

### A. Better Prompt Templates (30+ NEW prompts)

**Focus on:**
- Short, punchy sentences (5-15 words)
- Conversational tone (how people actually text/speak)
- Variety of contexts (work, relationships, daily life)
- Different intensities (mild to extreme emotions)
- Avoid metaphors and flowery language

**New Prompt Categories:**

1. **Direct Statements (10 prompts)**
   - "Write a short, direct sentence someone would say when feeling {emotion}."
   - "Create a one-sentence text message expressing {emotion}."
   - "Write what someone would blurt out loud when experiencing {emotion}."

2. **Action-Based (10 prompts)**
   - "Describe a simple action someone does when feeling {emotion}."
   - "Write a sentence showing {emotion} through body language or behavior."
   - "What does someone DO (not feel) when experiencing {emotion}?"

3. **Context-Specific (10 prompts)**
   - "Write a {emotion} sentence about work or school."
   - "Express {emotion} in a sentence about a relationship."
   - "Create a {emotion} sentence about social media or technology."
   - "Write {emotion} in the context of food, cooking, or eating."

4. **Intensity Variations (10 prompts)**
   - "Write a MILD {emotion} sentence (barely noticeable)."
   - "Write an EXTREME {emotion} sentence (overwhelming)."
   - "Express {emotion} in a subtle, understated way."

5. **Question/Exclamation Format (5 prompts)**
   - "Write a question someone asks when feeling {emotion}."
   - "Create an exclamation expressing {emotion}."

### B. Better System Prompts

Replace literary focus with conversational focus:

```
"You are generating training data for emotion classification.
Write SHORT (5-15 words), NATURAL sentences that sound like:
- Text messages
- Social media posts
- Casual conversation
- Internal thoughts

AVOID:
- Metaphors and poetry
- Descriptions of physical sensations
- Literary language
- Clichés about 'warm sunshine' or 'hearts filling'

FOCUS ON:
- How people actually talk
- Specific situations
- Authentic language
- Variety in structure and vocabulary

Respond with ONLY the sentence, nothing else."
```

### C. Adjusted Temperature & Sampling

Current settings are too creative (causing poetic language):

**OLD:**
- temperature: 0.9-1.3 (too high, encourages creativity)
- top_p: 0.85-0.95

**NEW:**
- temperature: 0.7-1.0 (more grounded)
- top_p: 0.9 (fixed, more consistent)
- frequency_penalty: 0.5 (higher, blocks repetition more)
- presence_penalty: 0.5 (higher, encourages topic diversity)

### D. Post-Processing Improvements

**Add Length Filters:**
- Minimum: 3 words
- Maximum: 20 words (cut off overly complex sentences)

**Add Pattern Detection:**
- Flag sentences starting with "As..." (keep max 10% per emotion)
- Flag sentences with metaphors (keep max 15% per emotion)
- Flag sentences with "warm," "golden," "heart," "chest" (limit usage)

**Add Diversity Scoring:**
- Check vocabulary overlap within each emotion
- Ensure 50%+ of sentences have unique starting words
- Vary sentence structures (questions, exclamations, statements)

### E. Sample More Contexts

Add explicit context examples to prompts:

**Contexts to include:**
- Work/school frustrations or wins
- Relationships (romantic, family, friends)
- Technology/social media
- Daily routines
- Unexpected events
- Physical activities
- Creative pursuits
- Food/eating
- Travel
- Personal growth

---

## Recommended Changes to `generate_dataset.py`

### 1. Update Prompt Templates (Lines 132-156)

Replace with 30+ new prompts focusing on:
- Direct statements
- Conversational language
- Specific contexts
- Varied structures

### 2. Update System Prompts (Lines 159-165)

Replace literary focus with conversational focus.

### 3. Adjust Parameters (Lines 168-186)

```python
temperature = random.uniform(0.7, 1.0)   # Lower = more grounded
top_p = 0.9                               # Fixed for consistency
frequency_penalty = 0.5                   # Higher = less repetition
presence_penalty = 0.5                    # Higher = more diversity
max_tokens = 50                           # Shorter responses
```

### 4. Add Post-Processing Filters

After generation, filter out:
- Sentences > 20 words
- Sentences < 3 words
- Too many metaphor-heavy sentences
- Repetitive sentence starters

---

## Re-Generation Plan

### Phase 1: Small Test (Recommended First)

```python
SENTENCES_PER_EMOTION = 100  # Test with 100 per emotion (1,000 total)
```

**Expected:**
- Cost: ~$0.05
- Time: 5-10 minutes
- Purpose: Validate prompt improvements

**Review test batch manually:**
- Check for natural language
- Verify variety
- Confirm conversational tone

### Phase 2: Medium Test

```python
SENTENCES_PER_EMOTION = 1000  # 10,000 total
```

**Expected:**
- Cost: ~$0.50
- Time: 30-60 minutes
- Purpose: Check diversity at scale

### Phase 3: Full Re-Generation

```python
SENTENCES_PER_EMOTION = 10000  # 100,000 total
```

**Expected:**
- Cost: ~$4-6
- Time: 6-10 hours
- Purpose: Final production dataset

---

## Success Metrics

Dataset is improved when:

1. **Naturalness**: 80%+ sentences sound like casual speech
2. **Variety**: <5% of sentences start with same word
3. **Length**: Average 8-12 words per sentence
4. **Authenticity**: Could pass as real social media posts/texts
5. **Clarity**: Each sentence clearly expresses ONE emotion

---

## Alternative: Mix Generated + Real Data

Consider supplementing with:
- Twitter/Reddit emotion datasets (public APIs)
- GoEmotions dataset (Google, 58K sentences, 27 emotions)
- Emotion lines from movie subtitles

This would add genuine human language patterns to balance LLM generation.
