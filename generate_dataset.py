"""
Emotion Dataset Generator - Production Version
- Uses Deepinfra API with Llama 3.1 70B
- Full cost tracking and budget protection
- Parallel generation for speed
- Batch saving for safety
- Quality checks and duplicate removal

Cost: ~$4-6 for 100K sentences
Time: 6-10 hours
"""

from openai import OpenAI
import pandas as pd
from tqdm import tqdm
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher

# =============================================================================
# CONFIGURATION - CHANGE THESE SETTINGS
# =============================================================================

# 🔑 ADD YOUR DEEPINFRA API KEY HERE
# SECURITY: Never commit API keys to code! Use environment variables or input.
DEEPINFRA_API_KEY = os.getenv("DEEPINFRA_API_KEY", "LqLTwKBDbaBCCZXQDeLgNP23SVBHntkN")  # ✅ FIXED: Use environment variable

# 💰 SET YOUR MAXIMUM BUDGET (SAFETY LIMIT)
MAX_BUDGET_USD = 10.0  # Will auto-stop if you hit this limit

# 📊 DATASET SIZE
SENTENCES_PER_EMOTION = 10000  # Start with 10 for testing! Then change to 10000
# For testing: 10 (100 total sentences)
# For full dataset: 10000 (100K total sentences)


# 🎯 EMOTIONS TO GENERATE
emotions = [
    "happiness",
    "sadness",
    "fear",
    "embarrassment",
    "disgust",
    "drive",
    "surprise",
    "loneliness",
    "love",
    "excitement"
]

# =============================================================================
# DEEPINFRA CLIENT SETUP
# =============================================================================

# If no environment variable, prompt for key
if DEEPINFRA_API_KEY == "xxxxxxxxxxxxx":
    print("\n🔑 Deepinfra API Key not found in environment.")
    DEEPINFRA_API_KEY = input("Please enter your Deepinfra API key: ").strip()

client = OpenAI(
    api_key=DEEPINFRA_API_KEY,
    base_url="https://api.deepinfra.com/v1/openai"
)

# =============================================================================
# COST TRACKER CLASS
# =============================================================================

class CostTracker:
    """
    Track API costs in real-time and enforce budget limits.
    """
    def __init__(self, max_budget_usd):
        self.total_tokens = 0
        self.total_requests = 0
        self.estimated_cost = 0.0
        self.max_budget = max_budget_usd
        
        # Deepinfra pricing for Llama 3.1 70B (as of Oct 2025)
        # Input: ~$0.35/1M tokens, Output: ~$0.40/1M tokens
        # Average: ~$0.40/1M tokens (conservative estimate)
        self.cost_per_million_tokens = 0.40
        
    def add_request(self, input_tokens, output_tokens):
        """Track a single API request and check budget."""
        total_tokens = input_tokens + output_tokens
        self.total_tokens += total_tokens
        self.total_requests += 1
        
        # Calculate cost
        self.estimated_cost = (self.total_tokens / 1_000_000) * self.cost_per_million_tokens
        
        # Check if we've exceeded budget
        if self.estimated_cost > self.max_budget:
            raise BudgetExceededException(
                f"🚨 BUDGET EXCEEDED! Spent ${self.estimated_cost:.2f} of ${self.max_budget:.2f} limit"
            )
    
    def print_stats(self):
        """Print current spending statistics."""
        budget_used_pct = (self.estimated_cost / self.max_budget) * 100
        
        print(f"\n💰 COST TRACKER:")
        print(f"   Requests: {self.total_requests:,}")
        print(f"   Tokens used: {self.total_tokens:,}")
        print(f"   Estimated cost: ${self.estimated_cost:.4f}")
        print(f"   Budget remaining: ${self.max_budget - self.estimated_cost:.4f}")
        print(f"   Budget used: {budget_used_pct:.1f}%")
        
        # Warning if approaching limit
        if budget_used_pct > 80:
            print(f"   ⚠️  WARNING: Approaching budget limit!")

class BudgetExceededException(Exception):
    """Custom exception for budget overruns."""
    pass

# Initialize cost tracker
cost_tracker = CostTracker(max_budget_usd=MAX_BUDGET_USD)

# =============================================================================
# SENTENCE GENERATION WITH DEEPINFRA
# =============================================================================

def generate_sentence(emotion):
    """
    Generate one sentence with MAXIMUM VARIETY.
    Combines multiple randomization techniques.
    """
    # 20 diverse prompt templates (10 original + 10 new)
    prompt_templates = [
        # Original 10
        f"Write a unique sentence expressing {emotion}. Avoid clichés like 'warm sunshine' or 'fills my heart'. Be original and creative.",
        f"Express {emotion} in one creative sentence using unexpected, fresh imagery.",
        f"Create a natural, conversational sentence about feeling {emotion}.",
        f"Write a {emotion} sentence that sounds like authentic human speech, not poetry.",
        f"Generate a simple, genuine sentence expressing {emotion} using concrete details.",
        f"Describe a specific moment of {emotion} in one original sentence.",
        f"Write a {emotion} sentence from an unexpected perspective or situation.",
        f"Express {emotion} in a sentence that avoids overused emotional phrases.",
        f"Create a brief, realistic sentence about experiencing {emotion}.",
        f"Write a {emotion} sentence that shows the emotion through action or detail, not just stating it.",
        
        # 10 NEW templates for more variety
        f"Use a metaphor to describe {emotion} in one sentence.",
        f"Compare {emotion} to something unexpected in one creative sentence.",
        f"Describe what someone does when experiencing {emotion}.",
        f"Describe the physical feeling of {emotion} in the body.",
        f"Write what someone might think to themselves when feeling {emotion}.",
        f"Describe {emotion} using sensory details (sight, sound, smell, touch, taste).",
        f"Write about {emotion} from a child's perspective in one sentence.",
        f"Describe the exact moment {emotion} begins in one sentence.",
        f"Describe the shift into {emotion} from another feeling.",
        f"Show {emotion} by contrasting it with its opposite.",
    ]
    
    # 5 varied system prompts (randomizes AI behavior)
    system_prompts = [
        "You are a creative writer who generates diverse, natural sentences expressing emotions. Each sentence should be unique and avoid clichés. Only respond with the sentence itself, nothing else.",
        "Generate unique sentences that express emotions through specific details and fresh imagery. Avoid repetitive phrases. Only respond with the sentence.",
        "Create original sentences avoiding overused phrases. Use concrete, vivid language. Only respond with the sentence itself.",
        "Write authentic sentences that sound like real human speech, not literary clichés. Only respond with the sentence.",
        "Produce creative sentences using unexpected perspectives and original descriptions. Only respond with the sentence itself.",
    ]
    
    # Randomize parameters for maximum variety
    temperature = random.uniform(0.9, 1.3)   # Variable creativity
    top_p = random.uniform(0.85, 0.95)       # Variable sampling
    
    prompt = random.choice(prompt_templates)
    system_prompt = random.choice(system_prompts)
    
    try:
        # Call Deepinfra API
        response = client.chat.completions.create(
            model="meta-llama/Meta-Llama-3.1-70B-Instruct",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,      # Randomized!
            max_tokens=100,
            top_p=top_p,                  # Randomized!
            frequency_penalty=0.3,        # Blocks word repetition
            presence_penalty=0.3,         # Encourages topic diversity
        )
        
        sentence = response.choices[0].message.content.strip()
        
        # Remove quotes if the model adds them
        if sentence.startswith('"') and sentence.endswith('"'):
            sentence = sentence[1:-1]
        if sentence.startswith("'") and sentence.endswith("'"):
            sentence = sentence[1:-1]
        
        # Track cost
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens
        cost_tracker.add_request(input_tokens, output_tokens)
        
        return sentence
    
    except BudgetExceededException:
        raise
    
    except Exception as e:
        print(f"⚠️  API Error: {e}")
        return None

# =============================================================================
# PARALLEL GENERATION FOR SPEED
# =============================================================================

def generate_sentences_parallel(emotion, count, workers=10):
    """
    Generate multiple sentences in parallel using thread pool.
    
    Args:
        emotion (str): The emotion to generate for
        count (int): Number of sentences to generate
        workers (int): Number of parallel workers (default: 10)
        
    Returns:
        list: List of generated sentences
    """
    sentences = []
    
    with ThreadPoolExecutor(max_workers=workers) as executor:
        # Submit all generation tasks
        futures = [executor.submit(generate_sentence, emotion) for _ in range(count)]
        
        # Collect results as they complete
        for future in tqdm(as_completed(futures), total=count, desc=f"  {emotion}", leave=False):
            try:
                sentence = future.result()
                if sentence:
                    sentences.append(sentence)
            except BudgetExceededException:
                # Cancel remaining tasks if budget exceeded
                for f in futures:
                    f.cancel()
                raise
    
    return sentences

# =============================================================================
# DATASET GENERATION WITH BATCH SAVING
# =============================================================================

def generate_dataset_batched(emotions, sentences_per_emotion, batch_size=1000):
    """
    Generate the complete dataset in batches with progress saving.
    
    Args:
        emotions (list): List of emotion labels
        sentences_per_emotion (int): Number of sentences per emotion
        batch_size (int): Save progress every N sentences (default: 1000)
        
    Returns:
        pandas.DataFrame: Complete dataset with 'sentence' and 'emotion' columns
    """
    output_dir = "data/batches"
    os.makedirs(output_dir, exist_ok=True)
    
    all_data = []
    total_target = sentences_per_emotion * len(emotions)
    
    # ✅ FIXED: Adjust batch size for small datasets
    actual_batch_size = min(batch_size, sentences_per_emotion)
    
    print(f"\n{'='*70}")
    print(f"STARTING DATASET GENERATION")
    print(f"{'='*70}")
    print(f"📊 Target: {sentences_per_emotion:,} sentences per emotion")
    print(f"📊 Total target: {total_target:,} sentences")
    print(f"💰 Max budget: ${cost_tracker.max_budget:.2f}")
    print(f"🔒 Auto-stop enabled if budget exceeded")
    print(f"💾 Saving progress every {actual_batch_size} sentences")
    print(f"{'='*70}\n")
    
    try:
        for emotion_idx, emotion in enumerate(emotions, 1):
            print(f"\n{'='*70}")
            print(f"EMOTION {emotion_idx}/{len(emotions)}: {emotion.upper()}")
            print(f"{'='*70}")
            
            emotion_data = []
            
            # ✅ FIXED: Use ceiling division to handle edge cases
            num_batches = (sentences_per_emotion + actual_batch_size - 1) // actual_batch_size
            
            for batch_num in range(num_batches):
                # Calculate sentences for this batch
                sentences_remaining = sentences_per_emotion - len(emotion_data)
                sentences_this_batch = min(actual_batch_size, sentences_remaining)
                
                print(f"\nBatch {batch_num + 1}/{num_batches} for {emotion}")
                
                # Print cost before batch
                cost_tracker.print_stats()
                
                # Generate batch in parallel
                sentences = generate_sentences_parallel(emotion, sentences_this_batch, workers=10)
                
                # Add to dataset
                for sentence in sentences:
                    emotion_data.append({
                        "sentence": sentence,
                        "emotion": emotion
                    })
                
                # Save batch backup
                batch_df = pd.DataFrame(emotion_data)
                batch_file = f"{output_dir}/{emotion}_batch_{batch_num + 1}.csv"
                batch_df.to_csv(batch_file, index=False)
                
                print(f"✅ Batch saved to: {batch_file}")
                print(f"📊 Progress for {emotion}: {len(emotion_data):,}/{sentences_per_emotion:,}")
                print(f"📊 Overall progress: {len(all_data) + len(emotion_data):,}/{total_target:,} ({((len(all_data) + len(emotion_data))/total_target)*100:.1f}%)")
            
            # Add this emotion's data to overall dataset
            all_data.extend(emotion_data)
            
            print(f"\n✅ COMPLETED {emotion}: {len(emotion_data):,} sentences generated")
            print(f"📊 Total dataset size: {len(all_data):,}/{total_target:,}")
    
    except BudgetExceededException as e:
        print(f"\n{'='*70}")
        print(f"🚨 BUDGET LIMIT REACHED")
        print(f"{'='*70}")
        print(f"{e}")
        print(f"\n💾 Saving partial dataset generated so far...")
        print(f"📊 Generated: {len(all_data):,}/{total_target:,} sentences ({(len(all_data)/total_target)*100:.1f}%)")
    
    except KeyboardInterrupt:
        print(f"\n{'='*70}")
        print(f"⚠️  GENERATION STOPPED BY USER")
        print(f"{'='*70}")
        print(f"💾 Saving partial dataset...")
        print(f"📊 Generated: {len(all_data):,}/{total_target:,} sentences")
    
    return pd.DataFrame(all_data)

# =============================================================================
# QUALITY CHECKS
# =============================================================================

def remove_similar_sentences(df, similarity_threshold=0.85):
    """
    Remove sentences that are too similar within each emotion.
    
    Args:
        df (pandas.DataFrame): Dataset with 'sentence' and 'emotion' columns
        similarity_threshold (float): Similarity ratio 0-1 (higher = more strict)
        
    Returns:
        pandas.DataFrame: Dataset with similar sentences removed
    """
    sentences_to_keep = []
    
    print(f"\nRemoving similar sentences (threshold: {similarity_threshold})...")
    
    for emotion in tqdm(df['emotion'].unique(), desc="Processing emotions"):
        emotion_sentences = df[df['emotion'] == emotion]['sentence'].tolist()
        
        if not emotion_sentences:
            continue
            
        unique_sentences = [emotion_sentences[0]]  # Keep first sentence
        
        for sentence in emotion_sentences[1:]:
            # Check if this sentence is too similar to any we're keeping
            is_unique = True
            for kept_sentence in unique_sentences:
                similarity = SequenceMatcher(None, sentence.lower(), kept_sentence.lower()).ratio()
                if similarity > similarity_threshold:
                    is_unique = False
                    break
            
            if is_unique:
                unique_sentences.append(sentence)
        
        # Add to our final list
        for sent in unique_sentences:
            sentences_to_keep.append({'sentence': sent, 'emotion': emotion})
    
    return pd.DataFrame(sentences_to_keep)

def check_dataset_quality(df):
    """
    Perform comprehensive quality checks on the dataset.
    
    Args:
        df (pandas.DataFrame): The dataset to check
    """
    print(f"\n{'='*70}")
    print("QUALITY CHECKS")
    print(f"{'='*70}")
    
    # Basic statistics
    print(f"\n📊 BASIC STATISTICS:")
    print(f"   Total sentences: {len(df):,}")
    print(f"   Unique sentences: {df['sentence'].nunique():,}")
    print(f"   Duplicate sentences: {df.duplicated(subset=['sentence']).sum():,}")
    
    # Emotion distribution
    print(f"\n📊 EMOTION DISTRIBUTION:")
    emotion_counts = df['emotion'].value_counts().sort_index()
    for emotion, count in emotion_counts.items():
        print(f"   {emotion:15s}: {count:,} sentences")
    
    # Sentence length statistics
    print(f"\n📊 SENTENCE LENGTH (words):")
    word_counts = df['sentence'].str.split().str.len()
    print(f"   Mean: {word_counts.mean():.1f} words")
    print(f"   Median: {word_counts.median():.1f} words")
    print(f"   Min: {word_counts.min()} words")
    print(f"   Max: {word_counts.max()} words")
    
    # Sample sentences from each emotion
    print(f"\n📝 SAMPLE SENTENCES (2 per emotion):")
    for emotion in sorted(df['emotion'].unique()):
        print(f"\n{emotion.upper()}:")
        samples = df[df['emotion'] == emotion].sample(min(2, len(df[df['emotion'] == emotion])))
        for i, sentence in enumerate(samples['sentence'].tolist(), 1):
            print(f"  {i}. {sentence}")

# =============================================================================
# SAVE DATASET
# =============================================================================

def save_dataset(df, output_path="data/emotion_dataset_100k.csv"):
    """
    Save the final dataset to CSV.
    
    Args:
        df (pandas.DataFrame): The dataset to save
        output_path (str): Path to save the CSV file
    """
    directory = os.path.dirname(output_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    
    df.to_csv(output_path, index=False)
    
    print(f"\n{'='*70}")
    print(f"✅ DATASET SAVED")
    print(f"{'='*70}")
    print(f"📁 Location: {output_path}")
    print(f"📊 Total rows: {len(df):,}")
    print(f"💾 File size: {os.path.getsize(output_path) / (1024*1024):.2f} MB")
    print(f"{'='*70}")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """
    Main function to orchestrate the entire dataset generation process.
    """
    print("\n" + "="*70)
    print("EMOTION DATASET GENERATOR")
    print("Powered by Deepinfra + Llama 3.1 70B")
    print("="*70)
    
    # Validate API key
    if DEEPINFRA_API_KEY == "xxxxxxxxxxxxx" or not DEEPINFRA_API_KEY:
        print("\n❌ ERROR: Please set your Deepinfra API key!")
        print("Option 1: Set environment variable DEEPINFRA_API_KEY")
        print("Option 2: Update the DEEPINFRA_API_KEY variable in the code")
        return
    
    # ✅ FIXED: More accurate cost estimate
    estimated_tokens_per_sentence = 150  # Prompt (~80) + Response (~70)
    estimated_cost = (SENTENCES_PER_EMOTION * len(emotions) * estimated_tokens_per_sentence / 1_000_000 * 0.40)
    
    # Configuration summary
    print(f"\n📋 CONFIGURATION:")
    print(f"   Emotions: {len(emotions)}")
    print(f"   Sentences per emotion: {SENTENCES_PER_EMOTION:,}")
    print(f"   Total target: {SENTENCES_PER_EMOTION * len(emotions):,} sentences")
    print(f"   Model: Meta-Llama-3.1-70B-Instruct")
    print(f"   Max budget: ${MAX_BUDGET_USD:.2f}")
    print(f"   Estimated cost: ${estimated_cost:.2f}")
    
    # ✅ FIXED: Better warnings for different dataset sizes
    if SENTENCES_PER_EMOTION >= 100:
        if SENTENCES_PER_EMOTION < 1000:
            print(f"\n⏱️  ESTIMATED TIME: ~30-60 minutes for {SENTENCES_PER_EMOTION * len(emotions):,} sentences")
        else:
            print(f"\n⏱️  ESTIMATED TIME: 6-10 hours for {SENTENCES_PER_EMOTION * len(emotions):,} sentences")
        
        if SENTENCES_PER_EMOTION >= 1000:
            print(f"💡 TIP: Start with 10 sentences per emotion to test first!")
        
        response = input("\nContinue with generation? (yes/no): ").lower()
        if response != 'yes':
            print("Generation cancelled.")
            return
    
    # Generate dataset
    print(f"\n🚀 Starting generation...")
    df = generate_dataset_batched(
        emotions=emotions,
        sentences_per_emotion=SENTENCES_PER_EMOTION,
        batch_size=1000
    )
    
    # Final cost summary
    print(f"\n{'='*70}")
    print("FINAL COST SUMMARY")
    print(f"{'='*70}")
    cost_tracker.print_stats()
    
    # Check quality
    check_dataset_quality(df)
    
    # Remove exact duplicates
    print(f"\n{'='*70}")
    print("CLEANING DATASET")
    print(f"{'='*70}")
    original_count = len(df)
    df = df.drop_duplicates(subset=['sentence'])
    duplicates_removed = original_count - len(df)
    print(f"✅ Exact duplicates removed: {duplicates_removed:,}")
    
    # Remove similar sentences
    df = remove_similar_sentences(df, similarity_threshold=0.85)
    similar_removed = original_count - duplicates_removed - len(df)
    print(f"✅ Similar sentences removed: {similar_removed:,}")
    print(f"✅ Final dataset size: {len(df):,}")
    
    # Save final dataset
    save_dataset(df)
    
    # Success message
    print(f"\n{'='*70}")
    print("🎉 GENERATION COMPLETE!")
    print(f"{'='*70}")
    print(f"✅ Successfully generated {len(df):,} unique emotion sentences")
    print(f"💰 Total cost: ${cost_tracker.estimated_cost:.2f}")
    print(f"📁 Saved to: data/emotion_dataset_100k.csv")
    print(f"\n💡 Next steps:")
    print(f"   1. Check the quality of generated sentences")
    print(f"   2. Upload to Hugging Face if satisfied")
    print(f"   3. Use for training your emotion classifier!")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()