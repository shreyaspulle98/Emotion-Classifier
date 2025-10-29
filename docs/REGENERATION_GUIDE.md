# Quick Dataset Re-Generation Guide

## Summary: What You Did Originally

**Tool:** DeepInfra API with LLaMA 3.1 70B Instruct
**Cost:** ~$4-6 for 100K sentences
**Method:** 20 prompt templates with randomized parameters
**Result:** 99,781 sentences (good variety, but too literary/poetic)

### Original Prompts Were:
- "Write a unique sentence expressing {emotion}..."
- "Express {emotion} in one creative sentence..."
- "Use a metaphor to describe {emotion}..."
- (17 more similar templates)

### Original Parameters:
- Temperature: 0.9-1.3 (high creativity)
- top_p: 0.85-0.95
- frequency_penalty: 0.3
- presence_penalty: 0.3
- max_tokens: 100

### Problems Found:
1. Too poetic/literary (metaphors, flowery language)
2. Repetitive structures (many start with "As...")
3. Not conversational enough
4. Some sentences too long/complex

---

## How to Re-Generate (Improved Version)

### Option 1: Use New Script (Recommended)

```bash
# 1. Test with small batch first (100 sentences per emotion = 1000 total)
python generate_dataset_v2.py

# Edit generate_dataset_v2.py first:
# Line 34: SENTENCES_PER_EMOTION = 100  # For testing

# Expected: ~$0.05, 5-10 minutes
```

**Review the output:**
- Check `data/batches_v2/` folder
- Read sample sentences
- Confirm they're more natural/conversational

```bash
# 2. If satisfied, scale up to medium test
# Edit generate_dataset_v2.py:
# Line 34: SENTENCES_PER_EMOTION = 1000  # 10K total

python generate_dataset_v2.py

# Expected: ~$0.50, 30-60 minutes
```

```bash
# 3. Full production run
# Edit generate_dataset_v2.py:
# Line 34: SENTENCES_PER_EMOTION = 10000  # 100K total

python generate_dataset_v2.py

# Expected: ~$4-6, 6-10 hours
```

### Option 2: Modify Original Script

If you prefer editing `generate_dataset.py`:

1. **Update prompt templates (lines 132-156):**
   - Replace with conversational prompts
   - Add context-specific prompts (work, relationships, food, etc.)
   - Include intensity variations (mild, intense)

2. **Update system prompts (lines 159-165):**
   - Change focus from "creative writer" to "conversational text"
   - Add explicit anti-cliché instructions
   - Emphasize brevity (5-15 words)

3. **Adjust parameters (lines 168-186):**
   ```python
   temperature = random.uniform(0.7, 1.0)   # Lower
   top_p = 0.9                               # Fixed
   max_tokens = 50                           # Shorter
   frequency_penalty = 0.5                   # Higher
   presence_penalty = 0.5                    # Higher
   ```

4. **Add length filtering:**
   - Filter out sentences < 3 words
   - Filter out sentences > 20 words

---

## What Changed in V2

### ✅ Better Prompts (40+ templates)

**NEW: Direct statements**
- "Write a short sentence someone would say when feeling {emotion}"
- "Create a one-sentence text message expressing {emotion}"

**NEW: Context-specific**
- "Write a {emotion} sentence about work or school"
- "Express {emotion} about a relationship"
- "Create a {emotion} sentence about social media"

**NEW: Intensity variations**
- "Write a MILD {emotion} sentence"
- "Write an INTENSE {emotion} sentence"

### ✅ Better System Prompts

```
Generate SHORT (5-15 words) natural sentences.

Sound like:
- Text messages
- Social media posts
- Casual conversation

AVOID:
- Metaphors and poetry
- Physical descriptions
- Literary language
- Clichés

Respond with ONLY the sentence.
```

### ✅ Better Parameters

- Temperature: 0.7-1.0 (was 0.9-1.3) → More grounded
- top_p: 0.9 fixed (was 0.85-0.95) → More consistent
- max_tokens: 50 (was 100) → Shorter sentences
- frequency_penalty: 0.5 (was 0.3) → Less repetition
- presence_penalty: 0.5 (was 0.3) → More diversity

### ✅ New Quality Filters

- Length filter: 3-20 words only
- Poetic language detector (rejects metaphor-heavy sentences)
- Pattern diversity checker (flags repetitive starts)
- Auto-generation of extra sentences to compensate for filtering

---

## Step-by-Step Regeneration Process

### Phase 1: Setup

```bash
# 1. Make sure you have your API key
export DEEPINFRA_API_KEY="your-key-here"

# Or edit line 27 in generate_dataset_v2.py
```

### Phase 2: Small Test (100 per emotion)

```bash
# 2. Edit generate_dataset_v2.py
# Line 34: SENTENCES_PER_EMOTION = 100

# 3. Run
python generate_dataset_v2.py

# 4. Check output
ls -la data/batches_v2/
head -20 data/batches_v2/happiness_batch_1.csv

# 5. Manually review - are sentences more natural?
```

**What to look for:**
- ✅ Shorter sentences (5-15 words)
- ✅ Conversational tone ("I'm so happy!" not "A warmth spread...")
- ✅ Variety in structure
- ✅ Fewer "As..." starts
- ✅ Minimal metaphors

### Phase 3: Medium Test (1000 per emotion)

```bash
# If Phase 1 looked good:

# 1. Edit SENTENCES_PER_EMOTION = 1000
# 2. Run python generate_dataset_v2.py
# 3. Check diversity stats in output
# 4. Look for pattern repetition
```

### Phase 4: Full Production (10000 per emotion)

```bash
# If Phase 2 looked good:

# 1. Edit SENTENCES_PER_EMOTION = 10000
# 2. Run python generate_dataset_v2.py
# 3. Let it run for 6-10 hours (can run overnight)
# 4. Output will be: data/emotion_dataset_100k_v2.csv
```

### Phase 5: Compare Datasets

```bash
# Compare old vs new
head -50 data/emotion_dataset_100k.csv > old_sample.txt
head -50 data/emotion_dataset_100k_v2.csv > new_sample.txt

# Manually review both files
```

### Phase 6: Retrain Model

```bash
# If new dataset is better:

# 1. Backup old dataset
mv data/emotion_dataset_100k.csv data/emotion_dataset_100k_OLD.csv

# 2. Use new dataset
mv data/emotion_dataset_100k_v2.csv data/emotion_dataset_100k.csv

# 3. Retrain from scratch
python 02.preprocess_data.py
python 03.train_word2vec.py
python 04.train_classifier.py
python 05.evaluate_model.py

# 4. Compare accuracy
# Check if new model performs better
```

---

## Cost Estimates

| Phase | Sentences | Cost | Time |
|-------|-----------|------|------|
| Test (100/emotion) | 1,000 | ~$0.05 | 5-10 min |
| Medium (1K/emotion) | 10,000 | ~$0.50 | 30-60 min |
| Full (10K/emotion) | 100,000 | ~$4-6 | 6-10 hours |

**Budget Protection:**
- Script has `MAX_BUDGET_USD = 10.0` safety limit
- Auto-stops if exceeded
- Saves progress in batches every 1000 sentences

---

## Alternative: Mix Generated + Real Data

Instead of 100% LLM-generated, consider mixing:

### Option A: Use Existing Datasets

```bash
# 1. Download GoEmotions (Google's emotion dataset)
# https://github.com/google-research/google-research/tree/master/goemotions

# 2. Filter for your 10 emotions
# 3. Mix with your generated data (50/50 or 70/30)
```

### Option B: Scrape Real Text

```bash
# 1. Twitter API for emotion keywords
# 2. Reddit comments from relevant subreddits
# 3. Movie subtitle databases
# 4. Book quotes

# Mix with LLM-generated for diversity
```

### Option C: Hybrid Approach

1. Generate 50K sentences with LLM (cost: ~$2-3)
2. Add 50K from real datasets (free)
3. Best of both worlds: LLM variety + authentic human language

---

## Troubleshooting

### "Too many poetic sentences still"

- Increase `frequency_penalty` to 0.7
- Lower `temperature` to 0.6-0.9
- Add more explicit anti-metaphor prompts

### "Sentences too similar"

- Increase similarity threshold from 0.85 to 0.90
- Add more context-specific prompts
- Vary temperature more

### "Generation too slow"

- Increase `workers` from 10 to 20 (line 304)
- Use smaller `SENTENCES_PER_EMOTION` for testing
- Consider using faster model (e.g., LLaMA 3.1 8B, cheaper but lower quality)

### "Budget exceeded"

- Increase `MAX_BUDGET_USD` (line 31)
- Reduce `SENTENCES_PER_EMOTION`
- Use test phases first

---

## Quick Commands

```bash
# Check current dataset stats
wc -l data/emotion_dataset_100k.csv
head -20 data/emotion_dataset_100k.csv

# Check API key
echo $DEEPINFRA_API_KEY

# Run small test
python generate_dataset_v2.py  # After editing SENTENCES_PER_EMOTION=100

# Monitor generation (in another terminal)
watch -n 5 'ls -lh data/batches_v2/ | tail -20'

# Check progress
tail -f data/batches_v2/*.csv

# Compare sentence lengths
awk -F, '{print NF}' data/emotion_dataset_100k.csv | sort | uniq -c
```

---

## Expected Results

### V1 (Current) Sample:
```
"Her joy was a swarm of starlings that suddenly lifted from her shoulders..."
"As happiness swelled within, her chest expanded like a blooming flower..."
"A warmth spread through my chest as I watched the sun break through..."
```

### V2 (Improved) Expected:
```
"I'm so happy I could cry right now!"
"Best day ever, seriously."
"This is exactly what I needed today."
"Can't stop smiling after hearing that news!"
"I'm literally bouncing off the walls with excitement."
```

---

## Next Steps After Regeneration

1. **Compare datasets side-by-side**
   - Old vs new sentence quality
   - Length distributions
   - Pattern diversity

2. **Train both models**
   - Train on V1 dataset
   - Train on V2 dataset
   - Compare accuracy

3. **Test real-world performance**
   - Try real tweets/texts
   - Which model generalizes better?

4. **Consider ensemble**
   - Mix both datasets
   - Train on combined data
   - Might get best of both worlds

---

## Questions to Ask Yourself

Before regenerating:

1. **Is the current dataset actually bad?**
   - Check model accuracy (85%+ is good)
   - Test on real examples
   - Maybe it's fine as-is?

2. **What's the goal?**
   - Academic project → Keep V1 (interesting variety)
   - Production app → Use V2 (more realistic)
   - Research → Compare both

3. **Time vs quality tradeoff?**
   - 6-10 hours of generation
   - vs. using existing public datasets
   - vs. current 85% accuracy

---

## Recommendation

**For your use case, I recommend:**

1. ✅ **Start with small V2 test (100 per emotion)**
   - Cost: $0.05, Time: 10 minutes
   - See if you like the quality

2. ✅ **Compare with current dataset**
   - Is it actually better?
   - More natural? Less poetic?

3. ✅ **If better, do full generation**
   - Run overnight (10K per emotion)
   - Retrain model
   - Compare accuracy

4. ✅ **Consider mixing approaches**
   - 50% V2 generated
   - 50% real data (GoEmotions, Twitter, etc.)
   - Best of both worlds

**Don't waste time/money if current dataset works well!**
Check your model's real-world performance first.
