import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

train_df = pd.read_csv("data/emotion_dataset_100k.csv")

print("="*50)
print("DATASET OVERVIEW")
print("="*50)

print(f"\nTotal samples: {len(train_df)}")
print(f"Columns: {train_df.columns.tolist()}")
print(f"\nFirst 5 rows:")
print(train_df.head())
print(f"\nMissing values:")
print(train_df.isnull().sum())

# Analyze emotion distribution (how many of each emotion)
print(f"\nEmotion distribution:")
# ['label'] = Access the 'label' column (which contains emotion labels)
# .value_counts() = Count how many of each emotion we have
emotion_counts = train_df['emotion'].value_counts()
print(emotion_counts)

# Analyze text length (how many words in each sentence)
# .str = Access string methods
# .split() = Split text into words (splits on spaces)
# .str.len() = Count how many words
train_df['text_length'] = train_df['sentence'].str.split().str.len()

print(f"\nText length statistics:")
# .mean() = Calculate average
print(f"Average words per text: {train_df['text_length'].mean():.2f}")
# .min() = Find minimum value
print(f"Min words: {train_df['text_length'].min()}")
# .max() = Find maximum value
print(f"Max words: {train_df['text_length'].max()}")

# Create visualizations (charts)
# plt.subplots() = Create a figure with multiple plots
# 1, 2 = 1 row, 2 columns of plots
# figsize=(14, 5) = Width and height in inches
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Bar chart of emotion distribution
# .plot() = Create a plot
# kind='bar' = Make it a bar chart
# ax=axes[0] = Put it in the first subplot
# color='skyblue' = Make bars light blue
emotion_counts.plot(kind='bar', ax=axes[0], color='skyblue')

# .set_title() = Add a title to the plot
# fontsize=14 = Size of the title text
# fontweight='bold' = Make text bold
axes[0].set_title('Emotion Distribution', fontsize=14, fontweight='bold')

# .set_xlabel() = Label for x-axis (horizontal)
axes[0].set_xlabel('Emotion Label')

# .set_ylabel() = Label for y-axis (vertical)
axes[0].set_ylabel('Count')

# .tick_params() = Adjust appearance of axis labels
# rotation=45 = Rotate labels 45 degrees so they don't overlap
axes[0].tick_params(axis='x', rotation=45)

# Plot 2: Histogram of text lengths
# .hist() = Create a histogram
# bins=30 = Divide data into 30 groups
# color='coral' = Orange-pink color
# edgecolor='black' = Black outlines on bars
axes[1].hist(train_df['text_length'], bins=30, color='coral', edgecolor='black')

axes[1].set_title('Text Length Distribution', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Number of Words')
axes[1].set_ylabel('Frequency')

# .tight_layout() = Automatically adjust spacing so plots don't overlap
plt.tight_layout()

# .savefig() = Save the figure as an image file
# dpi=300 = Resolution (dots per inch) - higher = better quality
# bbox_inches='tight' = Don't cut off any labels
plt.savefig('data_exploration.png', dpi=300, bbox_inches='tight')

print(f"\nVisualization saved as 'data_exploration.png'")

# .show() = Display the plots (optional in scripts)
# Note: In Cursor, you might not see the plot window, but the image is saved
# plt.show()

print("\n✅ Exploration complete!")