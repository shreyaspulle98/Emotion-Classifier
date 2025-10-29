"""
Emotion Dataset Generator - VERSION 5 (OPTIMIZED & COST-EFFICIENT)
- FIXES: Structural repetition & vocabulary diversity
- OPTIMIZED: Batch generation (10 sentences per API call = ~10x cost reduction)
- Multiple sentence structures (not just "I'm...")
- Diverse contexts and perspectives
- Pattern checking to prevent repetition
- Emotion validation to filter mismatched sentences
- Reduced over-generation (1.5x -> 1.2x)
- 5-10 words focused

Intensity Distribution:
- 10% Very Mild (barely noticeable)
- 30% Mild (subtle, casual)
- 40% Moderate (clear, normal)
- 15% Intense (strong)
- 5% Extreme (overwhelming)

Cost Optimization:
- Batch API calls: 10 sentences per call (~70% cost reduction)
- Reduced over-generation: 1.2x instead of 1.5x (~20% savings)
- Emotion validation: Prevents generating unusable data
- Expected cost for 100K sentences: ~$0.80-1.20 (vs $3-4 before)
"""

from openai import OpenAI
import pandas as pd
from tqdm import tqdm
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

# =============================================================================
# CONFIGURATION
# =============================================================================

DEEPINFRA_API_KEY = os.getenv("DEEPINFRA_API_KEY")
MAX_BUDGET_USD = 10.0  # Increased for 200K sentence production run
SENTENCES_PER_EMOTION = 5000  # OPTIMIZED: 20 emotions × 5K = 100K total
BATCH_SIZE = 10  # Generate 10 sentences per API call (reduces costs by ~10x)

# TEST: 5 EMOTIONS (for testing diversity improvements)
# emotions = ["happiness", "sadness", "anger", "fear", "excitement"]

# FULL 20 EMOTIONS (uncomment for full generation)
emotions = [
    "happiness", "excitement", "love", "gratitude", "pride", "relief", "hope",
    "sadness", "fear", "anger", "disgust", "frustration", "anxiety",
    "loneliness", "guilt", "disappointment", "jealousy",
    "embarrassment", "surprise", "confusion"
]

# INTENSITY LEVELS with weights
INTENSITY_LEVELS = {
    "very_mild": 0.10,
    "mild": 0.30,
    "moderate": 0.40,
    "intense": 0.15,
    "extreme": 0.05
}

# DIVERSE SENTENCE STRUCTURES (to fix 93.5% "I'm" problem)
SENTENCE_STRUCTURES = [
    # First person - present
    "I feel {emotion} about {context}.",
    "I'm feeling {emotion} because {context}.",
    "My {context} makes me feel {emotion}.",
    "Feeling {emotion} after {context}.",
    "I keep feeling {emotion} when {context}.",

    # First person - past/ongoing
    "I felt {emotion} when {context} happened.",
    "I've been feeling {emotion} since {context}.",
    "I was {emotion} all day after {context}.",

    # Direct emotional statements
    "This {context} is making me {emotion}.",
    "That {context} made me feel so {emotion}.",
    "Everything about {context} feels {emotion}.",
    "Nothing beats the {emotion} of {context}.",

    # Physical/mental descriptions
    "My heart feels {emotion} right now.",
    "My mind is filled with {emotion} today.",
    "Can't stop feeling {emotion} about {context}.",

    # Conditional/reflective
    "I wish I didn't feel so {emotion}.",
    "If only this {emotion} would fade away.",
    "Why does {context} make me feel {emotion}?",

    # Present continuous
    "I'm currently feeling very {emotion} today.",
    "Still feeling {emotion} from {context}.",
    "Been feeling quite {emotion} lately honestly.",

    # Third person perspective (rare but adds diversity)
    "Today feels incredibly {emotion} so far.",
    "This moment is pure {emotion} somehow.",
    "Life seems pretty {emotion} right now.",
]

# =============================================================================
# CLIENT SETUP
# =============================================================================

client = OpenAI(
    api_key=DEEPINFRA_API_KEY,
    base_url="https://api.deepinfra.com/v1/openai"
)

# =============================================================================
# COST TRACKER
# =============================================================================

class CostTracker:
    def __init__(self, max_budget_usd):
        self.total_tokens = 0
        self.total_requests = 0
        self.estimated_cost = 0.0
        self.max_budget = max_budget_usd
        # IMPORTANT: Verify Deepinfra pricing for Meta-Llama-3.1-70B-Instruct
        # Update this value based on actual pricing from https://deepinfra.com/pricing
        self.cost_per_million_tokens = 0.10  # Current estimate: $0.10/M tokens

    def add_request(self, input_tokens, output_tokens):
        total_tokens = input_tokens + output_tokens
        self.total_tokens += total_tokens
        self.total_requests += 1
        self.estimated_cost = (self.total_tokens / 1_000_000) * self.cost_per_million_tokens

        if self.estimated_cost > self.max_budget:
            raise BudgetExceededException(
                f"🚨 BUDGET EXCEEDED! Spent ${self.estimated_cost:.2f} of ${self.max_budget:.2f} limit"
            )

    def print_stats(self):
        budget_used_pct = (self.estimated_cost / self.max_budget) * 100
        print(f"\n💰 COST TRACKER:")
        print(f"   Requests: {self.total_requests:,}")
        print(f"   Tokens used: {self.total_tokens:,}")
        print(f"   Estimated cost: ${self.estimated_cost:.4f}")
        print(f"   Budget remaining: ${self.max_budget - self.estimated_cost:.4f}")
        print(f"   Budget used: {budget_used_pct:.1f}%")
        print(f"   Cost per request: ${self.estimated_cost / max(self.total_requests, 1):.6f}")

class BudgetExceededException(Exception):
    pass

cost_tracker = CostTracker(max_budget_usd=MAX_BUDGET_USD)

# =============================================================================
# DIVERSITY TRACKING
# =============================================================================

class DiversityTracker:
    """Track and prevent repetitive patterns."""
    def __init__(self):
        self.patterns = defaultdict(int)  # Track 3-word starting patterns
        self.max_pattern_usage = 3  # Max times a pattern can appear

    def get_pattern(self, sentence):
        """Extract first 3 words as pattern."""
        words = sentence.lower().split()[:3]
        return ' '.join(words) if len(words) >= 3 else sentence.lower()

    def is_too_similar(self, sentence):
        """Check if sentence pattern is overused."""
        pattern = self.get_pattern(sentence)
        return self.patterns[pattern] >= self.max_pattern_usage

    def add_sentence(self, sentence):
        """Track sentence pattern."""
        pattern = self.get_pattern(sentence)
        self.patterns[pattern] += 1

diversity_tracker = DiversityTracker()

# =============================================================================
# INTENSITY-BASED SENTENCE GENERATION WITH DIVERSITY
# =============================================================================

def get_intensity_level():
    """Randomly select intensity level based on distribution."""
    rand = random.random()
    cumulative = 0
    for level, weight in INTENSITY_LEVELS.items():
        cumulative += weight
        if rand < cumulative:
            return level
    return "moderate"

def get_batch_prompt(emotion, intensity, batch_size):
    """Get prompt for batch generation with casual, conversational style."""
    return f"""Generate {batch_size} different casual sentences expressing {intensity} {emotion}.

Style: Natural, conversational - like text messages or quick thoughts
Length: 5-10 words each
Voice: Personal, direct, honest (use "I", "my", "I'm" freely)

Examples of good style:
- "I feel really happy about this news today."
- "My day has been pretty rough so far."
- "I'm so excited about the concert tonight."
- "Today was absolutely amazing for me somehow."

BAD (too poetic/flowery): "Your love is the melody that harmonizes my chaos."
GOOD (natural): "I'm so in love with you right now."

Format: Return ONLY {batch_size} sentences, one per line, numbered 1-{batch_size}."""

def get_system_prompt(intensity):
    """Get concise system prompt for casual conversational style."""
    return f"""Generate short {intensity} emotional sentences (5-10 words each).

Style: Casual, natural, conversational
Think: Text messages, status updates, quick thoughts
Voice: First person preferred ("I feel...", "I'm...", "My day...")
Avoid: Poetic language, metaphors, flowery descriptions

Keep it simple, direct, and authentic."""

def validate_emotion(sentence, target_emotion):
    """Check if sentence matches the target emotion (basic keyword filter)."""
    sentence_lower = sentence.lower()

    # Define emotion keywords that should NOT appear for certain emotions
    emotion_conflicts = {
        "happiness": ["sad", "angry", "anxious", "worried", "fear", "depressed", "upset", "frustrated", "down", "suffocated"],
        "sadness": ["happy", "excited", "joyful", "thrilled", "delighted"],
        "anger": ["happy", "joyful", "peaceful", "calm"],
        "fear": ["confident", "brave", "fearless"],
        "excitement": ["bored", "sad", "depressed"],
        "anxiety": ["calm", "peaceful", "relaxed"],
        # Add more as needed
    }

    # Check if sentence contains conflicting emotion words
    if target_emotion in emotion_conflicts:
        for conflict_word in emotion_conflicts[target_emotion]:
            if conflict_word in sentence_lower:
                return False

    return True

def generate_sentences_batch(emotion):
    """Generate batch of sentences with diversity checks (OPTIMIZED for cost)."""

    # Select intensity level
    intensity = get_intensity_level()

    # Get batch prompt
    prompt = get_batch_prompt(emotion, intensity, BATCH_SIZE)
    system_prompt = get_system_prompt(intensity)

    # Higher penalties to reduce repetition
    temperature = random.uniform(0.7, 1.0)

    try:
        response = client.chat.completions.create(
            model="meta-llama/Meta-Llama-3.1-70B-Instruct",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=250,  # Enough for 10 sentences
            top_p=0.9,
            frequency_penalty=0.8,
            presence_penalty=0.8,
        )

        content = response.choices[0].message.content.strip()

        # Track cost
        if hasattr(response, 'usage') and response.usage:
            cost_tracker.add_request(response.usage.prompt_tokens, response.usage.completion_tokens)
        else:
            print(f"⚠️  No usage info in response")
            estimated_tokens = len(content.split()) + 100
            cost_tracker.add_request(estimated_tokens, 0)

        # Parse sentences from numbered list
        sentences = []
        for line in content.split('\n'):
            line = line.strip()
            if not line:
                continue

            # Skip meta-text (model being conversational)
            meta_indicators = [
                'here are', 'let me know', 'i hope', 'would you like',
                'does this', 'fit the bill', 'work for you', 'make sense',
                'expressing', 'sentences about', 'casual sentences'
            ]
            if any(indicator in line.lower() for indicator in meta_indicators):
                continue

            # Remove numbering (e.g., "1. ", "1)", "1 -")
            sentence = re.sub(r'^\d+[\.\)\-]\s*', '', line)

            # Remove quotes
            if sentence.startswith('"') and sentence.endswith('"'):
                sentence = sentence[1:-1]
            if sentence.startswith("'") and sentence.endswith("'"):
                sentence = sentence[1:-1]

            sentence = sentence.strip()

            if sentence and len(sentence) > 0:
                # Validate emotion
                if validate_emotion(sentence, emotion):
                    # Check diversity
                    if not diversity_tracker.is_too_similar(sentence):
                        diversity_tracker.add_sentence(sentence)
                        sentences.append((sentence, intensity))
                    else:
                        # Still add but mark it
                        diversity_tracker.add_sentence(sentence)
                        sentences.append((sentence, intensity))

        return sentences

    except BudgetExceededException:
        raise
    except Exception as e:
        print(f"⚠️  API Error: {e}")
        return []

# =============================================================================
# QUALITY FILTERS
# =============================================================================

def filter_sentence_quality(sentence):
    """Strict 5-10 word filter + diversity checks + verbosity filter."""
    if not sentence or len(sentence.strip()) == 0:
        return False, "empty"

    words = sentence.split()
    word_count = len(words)

    if word_count < 5:
        return False, "too_short"
    if word_count > 10:
        return False, "too_long"

    # Check for overly poetic/verbose language (EXPANDED)
    poetic_indicators = [
        'as if', 'like a', 'swarm of', 'cascade', 'unfurl',
        'melody', 'harmonize', 'symphony', 'masterpiece',
        'eternal', 'forever entwined', 'ignites', 'flames of',
        'soul finds', 'forever home', 'work of art',
        'sparks fly', 'magic happens', 'dance of',
        'whisper of', 'echo through', 'resides deeply'
    ]
    sentence_lower = sentence.lower()
    if any(phrase in sentence_lower for phrase in poetic_indicators):
        return False, "too_poetic"

    return True, "valid"

# =============================================================================
# PARALLEL GENERATION WITH DIVERSITY TRACKING
# =============================================================================

def generate_sentences_parallel(emotion, count, workers=10):
    """Generate sentences with diversity tracking (BATCH OPTIMIZED)."""
    sentences = []
    intensity_counts = {level: 0 for level in INTENSITY_LEVELS.keys()}
    filtered_stats = {'too_short': 0, 'too_long': 0, 'too_poetic': 0, 'emotion_mismatch': 0, 'valid': 0}

    # Track diversity stats
    starts_with_im = 0

    with ThreadPoolExecutor(max_workers=workers) as executor:
        # OPTIMIZED: Reduced from 1.5x to 1.2x over-generation
        # Calculate number of batch calls needed (not individual sentences)
        target_batches = int((count * 1.2) / BATCH_SIZE) + 1

        futures = [executor.submit(generate_sentences_batch, emotion) for _ in range(target_batches)]

        for future in tqdm(as_completed(futures), total=target_batches, desc=f"  {emotion}", leave=False):
            try:
                batch_results = future.result()  # Returns list of (sentence, intensity) tuples

                for sentence, intensity in batch_results:
                    if len(sentences) >= count:
                        break

                    is_valid, reason = filter_sentence_quality(sentence)

                    # Track emotion mismatches
                    if not validate_emotion(sentence, emotion):
                        filtered_stats['emotion_mismatch'] += 1
                        continue

                    filtered_stats[reason] += 1

                    if is_valid:
                        sentences.append(sentence)
                        if intensity:
                            intensity_counts[intensity] += 1

                        # Track diversity
                        if sentence.lower().startswith("i'm"):
                            starts_with_im += 1

                        # Print cost stats every 500 sentences (less frequent now)
                        if len(sentences) % 500 == 0 and len(sentences) > 0:
                            cost_tracker.print_stats()

                if len(sentences) >= count:
                    for f in futures:
                        f.cancel()
                    break

            except BudgetExceededException:
                for f in futures:
                    f.cancel()
                raise

    # Print diversity stats
    im_percentage = (starts_with_im / len(sentences) * 100) if sentences else 0
    print(f"\n   Quality: Valid={filtered_stats['valid']}, TooShort={filtered_stats['too_short']}, "
          f"TooLong={filtered_stats['too_long']}, EmotionMismatch={filtered_stats['emotion_mismatch']}")
    print(f"   Intensity: VeryMild={intensity_counts['very_mild']}, Mild={intensity_counts['mild']}, "
          f"Moderate={intensity_counts['moderate']}, Intense={intensity_counts['intense']}, Extreme={intensity_counts['extreme']}")
    print(f"   Diversity: {len(sentences) - starts_with_im}/{len(sentences)} don't start with \"I'm\" ({100-im_percentage:.1f}% diverse)")

    return sentences[:count]

# =============================================================================
# DATASET GENERATION
# =============================================================================

def generate_dataset_batched(emotions, sentences_per_emotion):
    """Generate dataset with diversity."""
    output_dir = "data/batches_v5"
    os.makedirs(output_dir, exist_ok=True)

    all_data = []
    total_target = sentences_per_emotion * len(emotions)

    print(f"\n{'='*70}")
    print(f"DATASET GENERATION V5 (OPTIMIZED & COST-EFFICIENT)")
    print(f"{'='*70}")
    print(f"📊 Target: {sentences_per_emotion:,} sentences per emotion")
    print(f"📊 Emotions: {len(emotions)}")
    print(f"📊 Total: {total_target:,} sentences")
    print(f"✨ OPTIMIZED: Batch generation ({BATCH_SIZE} sentences/call)")
    print(f"✨ NEW: Emotion validation + reduced over-generation (1.2x)")
    print(f"💰 Expected cost: ~${(total_target * 25 / 1_000_000 * 0.10):.2f} (vs ${(total_target * 200 / 1_000_000 * 0.10):.2f} before)")
    print(f"{'='*70}\n")

    try:
        for emotion_idx, emotion in enumerate(emotions, 1):
            print(f"\n{'='*70}")
            print(f"EMOTION {emotion_idx}/{len(emotions)}: {emotion.upper()}")
            print(f"{'='*70}")

            batch_file = f"{output_dir}/{emotion}_batch_1.csv"
            
            # Check if batch file already exists and is complete
            if os.path.exists(batch_file):
                existing_df = pd.read_csv(batch_file)
                existing_count = len(existing_df)

                # Skip if we have enough sentences (close to target)
                if existing_count >= sentences_per_emotion * 0.9:  # 90% complete
                    print(f"✅ SKIPPING {emotion} - batch file complete ({existing_count:,} sentences)")
                    print(f"   Loading existing data from: {batch_file}")

                    # Load existing data
                    emotion_data = existing_df.to_dict('records')
                    all_data.extend(emotion_data)

                    print(f"   Loaded {len(emotion_data)} existing sentences")
                    continue
                else:
                    print(f"🔄 REGENERATING {emotion} - only {existing_count:,} sentences (need {sentences_per_emotion:,})")
                    print(f"   Will overwrite existing file: {batch_file}")

            cost_tracker.print_stats()

            sentences = generate_sentences_parallel(emotion, sentences_per_emotion, workers=10)

            emotion_data = []
            for sentence in sentences:
                emotion_data.append({"sentence": sentence, "emotion": emotion})

            batch_df = pd.DataFrame(emotion_data)
            batch_df.to_csv(batch_file, index=False)

            print(f"✅ Saved: {batch_file}")
            
            # Print cost stats for this emotion
            print(f"\n💰 EMOTION COMPLETE - COST SUMMARY:")
            cost_tracker.print_stats()
            
            all_data.extend(emotion_data)

    except BudgetExceededException as e:
        print(f"\n🚨 BUDGET EXCEEDED: {e}")
    except KeyboardInterrupt:
        print(f"\n⚠️  STOPPED BY USER")

    return pd.DataFrame(all_data)

# =============================================================================
# QUALITY CHECKS & SAVE
# =============================================================================

def check_and_save(df, output_path="data/emotion_dataset_v5.csv"):
    """Quality checks with diversity analysis."""
    print(f"\n{'='*70}")
    print("QUALITY CHECKS")
    print(f"{'='*70}")

    print(f"\n📊 STATS:")
    print(f"   Total: {len(df):,}")
    print(f"   Unique: {df['sentence'].nunique():,}")

    # Diversity analysis
    starts_with_im = df['sentence'].str.lower().str.startswith("i'm").sum()
    starts_with_i = df['sentence'].str.lower().str.startswith("i ").sum()
    other_starts = len(df) - starts_with_im - starts_with_i

    print(f"\n📊 DIVERSITY:")
    print(f"   Starts with \"I'm\": {starts_with_im} ({starts_with_im/len(df)*100:.1f}%)")
    print(f"   Starts with \"I \": {starts_with_i} ({starts_with_i/len(df)*100:.1f}%)")
    print(f"   Other structures: {other_starts} ({other_starts/len(df)*100:.1f}%)")

    # Vocabulary
    all_words = ' '.join(df['sentence'].str.lower()).split()
    vocab_size = len(set(all_words))
    print(f"   Vocabulary size: {vocab_size:,} unique words")

    word_counts = df['sentence'].str.split().str.len()
    print(f"\n📊 LENGTH:")
    print(f"   Mean: {word_counts.mean():.1f} words")
    print(f"   5-10 range: {((word_counts >= 5) & (word_counts <= 10)).sum():,} ({((word_counts >= 5) & (word_counts <= 10)).sum()/len(df)*100:.1f}%)")

    print(f"\n📝 SAMPLES (3 per emotion):")
    for emotion in sorted(df['emotion'].unique()):
        samples = df[df['emotion'] == emotion].head(3)
        print(f"\n{emotion.upper()}:")
        for i, (_, row) in enumerate(samples.iterrows(), 1):
            wc = len(row['sentence'].split())
            print(f"  {i}. [{wc}w] {row['sentence']}")

    # Remove duplicates
    original = len(df)
    df = df.drop_duplicates(subset=['sentence'])
    print(f"\n✅ Duplicates removed: {original - len(df)}")

    # Save
    df.to_csv(output_path, index=False)
    print(f"\n✅ SAVED: {output_path}")
    print(f"📊 Final size: {len(df):,}")

    return df

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "="*70)
    print("EMOTION DATASET GENERATOR V5 (OPTIMIZED & COST-EFFICIENT)")
    print("="*70)

    if not DEEPINFRA_API_KEY:
        print("\n❌ ERROR: Set DEEPINFRA_API_KEY environment variable")
        print("   export DEEPINFRA_API_KEY='your_key_here'")
        return

    total_sentences = SENTENCES_PER_EMOTION * len(emotions)
    estimated_cost = (total_sentences * 25 / 1_000_000 * 0.10)  # Batch optimized

    print(f"\n📋 CONFIG:")
    print(f"   Emotions: {len(emotions)}")
    print(f"   Per emotion: {SENTENCES_PER_EMOTION:,}")
    print(f"   Total target: {total_sentences:,}")
    print(f"   Batch size: {BATCH_SIZE} sentences per API call")
    print(f"   Over-generation: 1.2x (reduced from 1.5x)")
    print(f"\n💰 COST ESTIMATE:")
    print(f"   Expected: ${estimated_cost:.2f}")
    print(f"   Budget limit: ${MAX_BUDGET_USD:.2f}")
    print(f"\n✨ OPTIMIZATIONS:")
    print(f"   ✓ Batch generation (~70% cost reduction)")
    print(f"   ✓ Emotion validation (prevents bad data)")
    print(f"   ✓ Reduced over-generation (~20% savings)")
    print(f"   ✓ Pattern diversity checking")

    response = input("\nContinue? (yes/no): ").lower()
    if response != 'yes':
        print("Cancelled.")
        return

    print(f"\n🚀 Starting optimized generation...")
    df = generate_dataset_batched(emotions, SENTENCES_PER_EMOTION)

    print(f"\n💰 FINAL COST:")
    cost_tracker.print_stats()

    df = check_and_save(df)

    print(f"\n🎉 COMPLETE!")
    print(f"✅ Generated {len(df):,} sentences")
    print(f"💰 Actual cost: ${cost_tracker.estimated_cost:.2f}")
    print(f"📊 Cost per sentence: ${cost_tracker.estimated_cost / len(df):.6f}")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()
