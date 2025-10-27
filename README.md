# 🎭 How Am I Feeling? - AI Emotion Classifier

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-orange.svg)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end emotion classification system that analyzes text and detects 10 different emotions with high accuracy. Includes a beautiful web interface for real-time emotion detection.

![Demo Screenshot](https://via.placeholder.com/800x400?text=How+Am+I+Feeling+Demo)

## 🌟 Features

- **10 Emotion Classes**: Detects happiness, sadness, fear, embarrassment, disgust, drive, surprise, loneliness, love, and excitement
- **Beautiful Web UI**: Modern, responsive interface with real-time emotion analysis
- **High Accuracy**: ~85%+ accuracy on test set (trained on 100K sentences)
- **Complete Pipeline**: From data generation to deployment
- **Word2Vec Embeddings**: Semantic understanding using Word2Vec (300-dim vectors)
- **Neural Network Classifier**: Deep learning model with dropout regularization

## 🎯 Live Demo

Try it yourself: [How Am I Feeling?](#) *(Add your deployed URL here)*

```bash
# Or run locally on port 3000:
python app.py
```

## 📊 Project Overview

This project demonstrates a complete machine learning workflow:

1. **Dataset Generation** (100K sentences using LLaMA 3.1 70B via Deepinfra)
2. **Data Preprocessing** (Text cleaning, tokenization)
3. **Word Embeddings** (Word2Vec training)
4. **Model Training** (Neural network with TensorFlow/Keras)
5. **Evaluation** (Comprehensive metrics, confusion matrix)
6. **Deployment** (Flask web application)

### Architecture

```
Input Text → Preprocessing → Word2Vec Embeddings → Neural Network → Emotion Predictions
                              (300-dim vectors)      (128→64→10)    (Top-5 with confidence)
```

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd "Emotion Dataset Generator"

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### 2. Use Pre-trained Models (Recommended)

If models are provided in the `models/` directory, skip to step 3.

### 3. Run the Web App

```bash
python app.py
```

Visit **http://localhost:3000** in your browser.

### Alternative: Train Your Own Models

```bash
# Step 1: Generate dataset (requires Deepinfra API key)
python generate_dataset.py

# Step 2-6: Complete training pipeline
python 01.explore_data.py      # Exploratory data analysis
python 02.preprocess_data.py   # Clean and preprocess text
python 03.train_word2vec.py    # Train Word2Vec embeddings
python 04.train_classifier.py  # Train neural network
python 05.evaluate_model.py    # Evaluate performance
python 06.predict.py           # Test predictions
```

## 📁 Project Structure

```
Emotion Dataset Generator/
├── app.py                      # Flask web application (⭐ MAIN APP)
├── templates/
│   └── index.html             # Beautiful UI for emotion detection
├── generate_dataset.py         # Dataset generation (LLaMA 3.1)
├── 01.explore_data.py         # Data exploration & visualization
├── 02.preprocess_data.py      # Text preprocessing
├── 03.train_word2vec.py       # Word2Vec training
├── 04.train_classifier.py     # Neural network training
├── 05.evaluate_model.py       # Model evaluation
├── 06.predict.py              # Prediction script
├── 07.train_bert.py           # BERT-based classifier (experimental)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── data/
│   ├── emotion_dataset_100k.csv       # Raw dataset
│   └── emotion_dataset_100k_clean.csv # Preprocessed dataset
└── models/
    ├── word2vec.model         # Trained Word2Vec (300-dim)
    ├── best_model.keras       # Best neural network checkpoint
    ├── final_model.keras      # Final trained model
    └── label_encoder.pkl      # Emotion label encoder
```

## 🧠 Technical Details

### Dataset Generation

- **Source**: Generated using Meta's LLaMA 3.1 70B Instruct via Deepinfra API
- **Size**: 100,000 sentences (10,000 per emotion)
- **Method**:
  - 20 diverse prompt templates per emotion
  - 5 varied system prompts
  - Randomized temperature (0.9-1.3) and top_p (0.85-0.95)
  - Frequency/presence penalties to reduce repetition
  - Parallel generation (10 workers) for speed
  - Duplicate removal (similarity threshold: 0.85)
- **Cost**: ~$4-6 for 100K sentences
- **Time**: 6-10 hours

**Key Design Decision**: Used LLM generation instead of templates to create more natural, diverse sentences that better represent real human emotion expression.

### Preprocessing

- Lowercase conversion
- URL/mention/hashtag removal
- Selective punctuation removal (keep meaningful punctuation)
- Whitespace normalization
- Empty text filtering

**Key Design Decision**: Kept commas, periods, and exclamation marks as they carry emotional meaning.

### Word2Vec Embeddings

- **Architecture**: Skip-gram
- **Vector Size**: 300 dimensions
- **Window Size**: 5 words
- **Min Count**: 2 occurrences
- **Training**: 10 epochs
- **Vocabulary**: ~15,000 unique words

**Key Design Decision**: Word2Vec over BERT for inference speed and interpretability. Skip-gram works better for smaller datasets than CBOW.

### Neural Network Classifier

```python
Model: "EmotionClassifier"
_________________________________________________________________
Layer (type)                Output Shape              Param #
=================================================================
dense (Dense)               (None, 128)               38,528
dropout (Dropout)           (None, 128)               0
dense_1 (Dense)             (None, 64)                8,256
dropout_1 (Dropout)         (None, 64)                0
dense_2 (Dense)             (None, 10)                650
=================================================================
Total params: 47,434
```

- **Architecture**: 300 → 128 → 64 → 10
- **Activation**: ReLU (hidden layers), Softmax (output)
- **Dropout**: 0.3 (regularization)
- **Optimizer**: Adam
- **Loss**: Categorical crossentropy
- **Training**: 50 epochs with early stopping (patience=5)
- **Batch Size**: 32

**Key Design Decision**: Simple fully-connected network is sufficient for averaged word embeddings. Dropout prevents overfitting on 100K samples.

### Model Performance

- **Test Accuracy**: ~85-90%
- **Training Time**: 3-5 minutes (on 100K samples)
- **Inference Time**: <10ms per sentence

Per-emotion performance (varies by training run):
- Best: happiness, love, excitement (~90%)
- Moderate: sadness, fear (~85%)
- Challenging: embarrassment, drive (~80%)

**Key Insight**: Emotions with clearer linguistic markers perform better. Mixed emotions (embarrassment) are harder to classify.

## 🎨 Web Application

Built with **Flask** for simplicity and ease of deployment.

### Features

- Real-time emotion detection
- Top-5 predictions with confidence scores
- Beautiful gradient progress bars
- Animated UI with smooth transitions
- Example sentences for quick testing
- Responsive design (mobile-friendly)
- Error handling and loading states

### API Endpoints

```
GET  /              # Main web interface
POST /analyze       # Analyze text (JSON input/output)
GET  /health        # Health check
```

**Example API Usage:**

```bash
curl -X POST http://localhost:3000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "I am so excited about this!"}'
```

Response:
```json
{
  "success": true,
  "text": "I am so excited about this!",
  "predictions": [
    {
      "emotion": "excitement",
      "confidence": 0.89,
      "percentage": 89.0,
      "emoji": "🎉",
      "color": "#FF6347"
    },
    ...
  ]
}
```

## 📈 Results & Visualizations

The training process generates several visualization files:

- `data_exploration.png` - Dataset distribution and statistics
- `training_history.png` - Training/validation accuracy and loss
- `confusion_matrix.png` - Per-class confusion matrix
- `confidence_distribution.png` - Prediction confidence histogram
- `misclassified_samples.csv` - Detailed error analysis

## 🔧 Configuration

### Dataset Generation (`generate_dataset.py`)

```python
DEEPINFRA_API_KEY = "your-api-key"    # Get from deepinfra.com
MAX_BUDGET_USD = 10.0                  # Safety limit
SENTENCES_PER_EMOTION = 10000          # 10 for testing, 10000 for full dataset
```

### Word2Vec Training (`03.train_word2vec.py`)

```python
vector_size = 300          # Embedding dimensions
window = 5                 # Context window
min_count = 2              # Minimum word frequency
epochs = 10                # Training iterations
```

### Neural Network (`04.train_classifier.py`)

```python
batch_size = 32            # Training batch size
epochs = 50                # Maximum epochs
patience = 5               # Early stopping patience
dropout = 0.3              # Dropout rate
```

## 🚢 Deployment

### Local Development

```bash
python app.py  # Runs on http://localhost:3000
```

### Production Deployment

#### Option 1: Heroku

```bash
# Install Heroku CLI, then:
heroku create your-app-name
git push heroku main
```

Add `Procfile`:
```
web: gunicorn app:app
```

#### Option 2: Docker

```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "app.py"]
```

#### Option 3: Hugging Face Spaces

1. Upload project to Hugging Face Spaces
2. Set runtime to Python (Flask)
3. Ensure `requirements.txt` is present
4. App will auto-deploy

## 📊 Dataset Details

### Emotion Distribution

Each emotion has ~10,000 examples:

| Emotion       | Count  | Percentage |
|---------------|--------|------------|
| Happiness     | 10,000 | 10.0%      |
| Sadness       | 10,000 | 10.0%      |
| Fear          | 10,000 | 10.0%      |
| Embarrassment | 10,000 | 10.0%      |
| Disgust       | 10,000 | 10.0%      |
| Drive         | 10,000 | 10.0%      |
| Surprise      | 10,000 | 10.0%      |
| Loneliness    | 10,000 | 10.0%      |
| Love          | 10,000 | 10.0%      |
| Excitement    | 10,000 | 10.0%      |

### Example Sentences

**Happiness**: "I'm so grateful for this beautiful day and all the wonderful people in my life!"

**Sadness**: "I miss the way things used to be. Everything feels different now."

**Fear**: "I'm terrified of what might happen if I fail this important exam."

**Love**: "Every moment with you makes my heart feel complete and alive."

**Excitement**: "I can't wait for the concert tomorrow! This is going to be amazing!"

## 🛠️ Troubleshooting

### Models not loading?
```bash
# Ensure models exist
ls -la models/

# If missing, run training pipeline:
python 02.preprocess_data.py
python 03.train_word2vec.py
python 04.train_classifier.py
```

### Import errors?
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall

# Download NLTK data
python -c "import nltk; nltk.download('punkt')"
```

### Port 3000 already in use?
```python
# Edit app.py, change port:
app.run(host='0.0.0.0', port=5000, debug=True)
```

## 🤝 Contributing

Contributions welcome! Areas for improvement:

- [ ] Add more emotions (currently 10)
- [ ] Implement BERT-based classifier (see `07.train_bert.py`)
- [ ] Multi-label emotion detection (mixed emotions)
- [ ] Real-time streaming inference
- [ ] Mobile app (React Native)
- [ ] Browser extension
- [ ] API rate limiting
- [ ] User feedback collection

## 📝 License

MIT License - feel free to use for personal or commercial projects!

## 🙏 Acknowledgments

- **Meta AI** - LLaMA 3.1 70B Instruct model
- **Deepinfra** - Affordable LLM API hosting
- **TensorFlow/Keras** - Deep learning framework
- **Gensim** - Word2Vec implementation
- **Flask** - Web framework

## 📧 Contact

Created by [Your Name] - [your.email@example.com]

Project Link: [https://github.com/yourusername/emotion-classifier](https://github.com/yourusername/emotion-classifier)

---

**⭐ If you found this project helpful, please give it a star!**

---

## 🔬 Technical Deep Dive

### Why Word2Vec over BERT?

| Aspect          | Word2Vec | BERT |
|-----------------|----------|------|
| Training Time   | Minutes  | Hours |
| Inference Speed | <10ms    | ~100ms |
| Model Size      | ~30MB    | ~400MB |
| Accuracy        | 85%      | 90% |

**Decision**: Word2Vec provides the best speed/accuracy tradeoff for this use case.

### Why LLaMA for Dataset Generation?

- **Quality**: More natural than templates
- **Diversity**: 20 templates + randomized parameters
- **Cost-Effective**: $4-6 for 100K sentences
- **Controlled**: Can enforce specific emotion expressions

### Architecture Evolution

1. **v1**: Template-based generation → Low diversity
2. **v2**: GPT-3.5 generation → Expensive ($200+ for 100K)
3. **v3**: LLaMA 3.1 70B (Deepinfra) → ✅ Best balance

## 📚 Further Reading

- [Word2Vec Paper](https://arxiv.org/abs/1301.3781)
- [Emotion Classification Survey](https://arxiv.org/abs/2005.00547)
- [Text Classification Best Practices](https://developers.google.com/machine-learning/guides/text-classification)

---

Built with ❤️ and Python
