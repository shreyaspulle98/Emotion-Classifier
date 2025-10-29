# Dataset Generation Optimization Summary

## Changes Made to `generate_dataset_v5.py`

### 1. ✅ Batch Generation (BIGGEST COST SAVER)
- **Before**: 1 API call per sentence
- **After**: 1 API call for 10 sentences
- **Impact**: ~70% cost reduction
- **Implementation**:
  - New `generate_sentences_batch()` function
  - Generates 10 sentences per API call
  - Parses numbered list output
  - Returns list of (sentence, intensity) tuples

### 2. ✅ Emotion Validation
- **Issue**: Model was generating wrong emotions (e.g., "anxious" labeled as "happiness")
- **Solution**: New `validate_emotion()` function
- **Impact**: Prevents wasted API calls on unusable data
- **How it works**: Keyword-based conflict detection (e.g., "sad" conflicts with "happiness")

### 3. ✅ Reduced Over-Generation
- **Before**: 1.5x over-generation (50% waste)
- **After**: 1.2x over-generation (20% buffer)
- **Impact**: ~20% additional savings
- **Reasoning**: Better quality filtering reduces need for large buffer

### 4. ✅ Removed Hardcoded API Key
- **Security fix**: API key must now be set as environment variable
- **No more**: Hardcoded fallback value
- **Better error message**: Tells user how to set the key

### 5. ✅ Updated Cost Tracking
- Added pricing verification comment (verify $0.10/M tokens rate)
- Better cost estimates in startup messages
- Shows cost per sentence at completion

---

## Expected Cost Improvements

### Before Optimization (v5 original):
- **API calls**: 150,000 (for 100K sentences with 1.5x over-generation)
- **Tokens per sentence**: ~200 (system + user + output)
- **Total tokens**: ~30M
- **Cost at $0.10/M**: **$3.00**
- **Cost at $0.40/M**: **$12.00**

### After Optimization (v5 optimized):
- **API calls**: ~12,000 (batch size 10, 1.2x over-generation)
- **Tokens per batch**: ~250 (system + user + 10 outputs)
- **Total tokens**: ~3M
- **Cost at $0.10/M**: **$0.30**
- **Cost at $0.40/M**: **$1.20**

### Savings:
- **At $0.10/M pricing**: Save $2.70 (90% reduction)
- **At $0.40/M pricing**: Save $10.80 (90% reduction)

---

## Next Steps

### Step 1: Verify Current Generation
Wait for the current `excitement` generation to complete (should reach 5K sentences).

### Step 2: Check Deepinfra Pricing
**CRITICAL**: Verify the actual pricing for `Meta-Llama-3.1-70B-Instruct`
- Visit: https://deepinfra.com/pricing
- Update `cost_per_million_tokens` in line 126 if needed
- Current value: $0.10/M (may be $0.40/M - big difference!)

### Step 3: Test Optimized Code (Small Test)
Before running the full 100K generation:

```bash
# Make a backup of current progress
cp -r data/batches_v5 data/batches_v5_backup

# Test with 1 emotion, 100 sentences
python generate_dataset_v5.py
# Edit the emotions list to just ["love"] and SENTENCES_PER_EMOTION = 100
# Run and verify:
# - Batch generation works
# - Emotion validation works
# - Cost tracking is accurate
# - Output quality is good
```

### Step 4: Run Full Generation
Once testing is successful:

```bash
# Set API key
export DEEPINFRA_API_KEY='your_actual_key'

# Run full generation
python generate_dataset_v5.py

# Expected:
# - 100K sentences total
# - 20 emotions × 5K each
# - Cost: ~$0.30-$1.20 (vs $3-12 before)
# - Time: Similar or faster (fewer API calls = less overhead)
```

### Step 5: Quality Check
After generation completes:

```bash
# Check for emotion mismatches in output
python -c "
import pandas as pd
df = pd.read_csv('data/emotion_dataset_v5.csv')
print('Total sentences:', len(df))
print('Unique sentences:', df['sentence'].nunique())
print('Sentences per emotion:')
print(df['emotion'].value_counts())
"

# Manually inspect some samples from each emotion
# Look for:
# - Wrong emotion keywords
# - Repetitive patterns
# - Quality issues
```

---

## Code Changes Summary

### New Functions:
1. `get_batch_prompt()` - Creates prompts for batch generation
2. `validate_emotion()` - Filters sentences with wrong emotions
3. `generate_sentences_batch()` - Replaces `generate_sentence()` for batch processing

### Modified Functions:
1. `generate_sentences_parallel()` - Now uses batch generation
2. `main()` - Better cost estimates and error messages

### New Configuration:
- `BATCH_SIZE = 10` - Sentences per API call

### Removed:
- Hardcoded API key fallback
- Old single-sentence generation function

---

## Monitoring During Generation

Watch for:
1. **Emotion mismatch count** - Should be low (<5%)
2. **Cost per batch** - Should be ~$0.000025 per batch at $0.10/M
3. **Quality stats** - Similar or better than before
4. **Diversity percentage** - Should maintain or improve

---

## Rollback Plan

If optimized version has issues:

```bash
# Restore backup
cp -r data/batches_v5_backup data/batches_v5

# Use git to restore old version
git checkout HEAD -- generate_dataset_v5.py

# Or keep both versions
cp generate_dataset_v5.py generate_dataset_v5_optimized.py
# Then restore old version from git
```

---

## Questions to Answer

1. **Pricing verification**: Is it $0.10/M or $0.40/M for Llama 3.1 70B on Deepinfra?
2. **Quality check**: Does batch generation maintain quality?
3. **Emotion validation**: Are we filtering too many valid sentences?
4. **Performance**: Is batch generation faster or slower?

---

## Expected Output

If everything works correctly, you should see:

```
======================================================================
EMOTION DATASET GENERATOR V5 (OPTIMIZED & COST-EFFICIENT)
======================================================================

📋 CONFIG:
   Emotions: 20
   Per emotion: 5,000
   Total target: 100,000
   Batch size: 10 sentences per API call
   Over-generation: 1.2x (reduced from 1.5x)

💰 COST ESTIMATE:
   Expected: $0.25
   Budget limit: $10.00

✨ OPTIMIZATIONS:
   ✓ Batch generation (~70% cost reduction)
   ✓ Emotion validation (prevents bad data)
   ✓ Reduced over-generation (~20% savings)
   ✓ Pattern diversity checking

Continue? (yes/no):
```

Good luck! 🚀
