# 🎭 Emotion Dataset Generator & Classifier

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-orange.svg)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A complete end-to-end emotion classification system featuring **20 emotions**, **100K+ training sentences**, and a beautiful web interface for real-time emotion detection.

## 🌟 Key Features

- **20 Emotion Classes**: happiness, excitement, love, gratitude, pride, relief, hope, sadness, fear, anger, disgust, frustration, anxiety, loneliness, guilt, disappointment, jealousy, embarrassment, surprise, confusion
- **100K+ Dataset**: High-quality sentences generated using LLaMA 3.1 70B Instruct
- **Beautiful Web UI**: Modern, responsive interface with real-time analysis
- **Cost-Efficient**: Only $0.22 to generate entire dataset!
- **Word2Vec Embeddings**: 300-dim semantic vectors for deep understanding
- **Neural Network Classifier**: Optimized for speed and accuracy

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
cd "Emotion Dataset Generator"

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### 2. Run the Web App

```bash
python app.py
```

Visit **http://localhost:3000** in your browser and start analyzing emotions!

### 3. Train Your Own Models (Optional)

```bash
# Complete training pipeline
python 01.explore_data.py      # Exploratory data analysis
python 02.preprocess_data.py   # Clean and preprocess text
python 03.train_word2vec.py    # Train Word2Vec embeddings
python 04.train_classifier.py  # Train neural network
python 05.evaluate_model.py    # Evaluate performance
```

## 📁 Project Structure

```
Emotion Dataset Generator/
├── app.py                      # ⭐ Main Flask web application
├── generate_dataset_v5.py      # Dataset generation (LLaMA 3.1)
├── templates/
│   └── index.html              # Beautiful UI for emotion detection
├── 01.explore_data.py          # Data exploration & visualization
├── 02.preprocess_data.py       # Text preprocessing
├── 03.train_word2vec.py        # Word2Vec embedding training
├── 04.train_classifier.py      # Neural network training
├── 05.evaluate_model.py        # Model evaluation & metrics
├── 06.predict.py               # Prediction script
├── data/
│   ├── emotion_dataset_v5.csv  # Final dataset (79,595 unique sentences)
│   └── batches_v5/             # Individual emotion batch files
├── models/
│   ├── word2vec.model          # Trained Word2Vec (300-dim)
│   ├── best_model.keras        # Best neural network checkpoint
│   ├── final_model.keras       # Final trained model
│   └── label_encoder.pkl       # Emotion label encoder
├── docs/                       # Additional documentation
│   ├── DATASET_IMPROVEMENT_PLAN.md
│   ├── OPTIMIZATION_SUMMARY.md
│   ├── REGENERATION_GUIDE.md
│   ├── V5_IMPROVEMENTS.md
│   └── HF_UPLOAD_STEPS.md
├── huggingface_upload/         # HuggingFace deployment files
└── archive/                    # Old versions (for reference)
```

## 📊 Dataset Generation (V5)

### Statistics

- **Total Generated**: 105,000 sentences
- **Unique Sentences**: 79,595 (after deduplication)
- **Emotions**: 20 (all balanced)
- **Cost**: $0.22 (2.2% of $10 budget!)
- **Time**: ~45 minutes
- **File Size**: 4.4 MB

### Key Optimizations

✅ **Batch Generation**: 10 sentences per API call (~70% cost reduction)
✅ **Emotion Validation**: Filters mismatched sentences
✅ **Pattern Diversity**: Prevents repetitive structures
✅ **Smart Over-generation**: 1.2x instead of 1.5x (~20% savings)

### Diversity Metrics

- **"I'm" sentences**: 23.1% (down from 93.5% in v1!)
- **"I " sentences**: 16.3%
- **Other structures**: 60.6% ✨

### Generation Method

```python
# Powered by LLaMA 3.1 70B Instruct via Deepinfra API
- Batch size: 10 sentences per call
- Temperature: 0.7-1.0 (randomized)
- Frequency penalty: 0.8
- Presence penalty: 0.8
- Concurrent workers: 10
```

## 🎨 Web Application

### Features

- ✨ Real-time emotion detection
- 📊 Top-5 predictions with confidence scores
- 🎨 Beautiful gradient progress bars
- ⚡ Sub-10ms inference time
- 📱 Responsive design (mobile-friendly)
- 🔍 Example sentences for quick testing

### API Endpoints

```bash
GET  /          # Main web interface
POST /analyze   # Analyze text (JSON input/output)
GET  /health    # Health check
```

**Example API Call:**

```bash
curl -X POST http://localhost:3000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "I am so excited about this!"}'
```

**Response:**

```json
{
  "success": true,
  "text": "I am so excited about this!",
  "predictions": [
    {
      "emotion": "excitement",
      "confidence": 0.89,
      "percentage": 89.0,
      "emoji": "🎉"
    },
    ...
  ]
}
```

## 🧠 Technical Architecture

### Word2Vec Embeddings

- **Architecture**: Skip-gram
- **Vector Size**: 300 dimensions
- **Window Size**: 5 words
- **Min Count**: 2 occurrences
- **Training**: 10 epochs
- **Vocabulary**: ~15,000 unique words

### Neural Network Classifier

```
Input (300-dim) → Dense(128) → Dropout(0.3) → Dense(64) → Dropout(0.3) → Dense(20) → Softmax
```

- **Total Parameters**: 47,434
- **Optimizer**: Adam
- **Loss**: Categorical Crossentropy
- **Training**: 50 epochs with early stopping
- **Batch Size**: 32

## 📈 Emotion Distribution

Each emotion has ~5,000 examples (happiness has 10,000):

| Emotion        | Count  | Emoji |
|----------------|--------|-------|
| Happiness      | 10,000 | 😊    |
| Excitement     | 5,000  | 🎉    |
| Love           | 5,000  | ❤️    |
| Gratitude      | 5,000  | 🙏    |
| Pride          | 5,000  | 💪    |
| Relief         | 5,000  | 😌    |
| Hope           | 5,000  | 🌟    |
| Sadness        | 5,000  | 😢    |
| Fear           | 5,000  | 😨    |
| Anger          | 5,000  | 😠    |
| Disgust        | 5,000  | 🤢    |
| Frustration    | 5,000  | 😤    |
| Anxiety        | 5,000  | 😰    |
| Loneliness     | 5,000  | 😔    |
| Guilt          | 5,000  | 😞    |
| Disappointment | 5,000  | 😕    |
| Jealousy       | 5,000  | 😒    |
| Embarrassment  | 5,000  | 😳    |
| Surprise       | 5,000  | 😲    |
| Confusion      | 5,000  | 😵    |

## 🚢 Deployment Options

### Local Development

```bash
python app.py  # Runs on http://localhost:3000
```

### Docker

```bash
docker build -t emotion-classifier .
docker run -p 3000:3000 emotion-classifier
```

### Hugging Face Spaces

See `huggingface_upload/` directory for deployment files.

## 🔧 Dataset Regeneration

To regenerate the dataset with your own API key:

```bash
# Set your Deepinfra API key
export DEEPINFRA_API_KEY='your-api-key-here'

# Run generation (with auto-yes)
echo "yes" | python generate_dataset_v5.py

# Or run interactively
python generate_dataset_v5.py
```

**Configuration** (`generate_dataset_v5.py`):
- `SENTENCES_PER_EMOTION`: 5000 (default)
- `BATCH_SIZE`: 10 sentences per API call
- `MAX_BUDGET_USD`: 10.0 (safety limit)

See `docs/REGENERATION_GUIDE.md` for detailed instructions.

## 📚 Documentation

- `README.md` - This file (main documentation)
- `QUICKSTART.md` - Quick start guide
- `DEPLOYMENT.md` - Deployment instructions
- `UPLOAD_GUIDE.md` - HuggingFace upload guide
- `docs/V5_IMPROVEMENTS.md` - V5 optimization details
- `docs/OPTIMIZATION_SUMMARY.md` - Cost optimization breakdown
- `docs/REGENERATION_GUIDE.md` - Dataset regeneration guide

## 🛠️ Troubleshooting

### Models not loading?

```bash
# Check if models exist
ls -la models/

# If missing, train from scratch
python 02.preprocess_data.py
python 03.train_word2vec.py
python 04.train_classifier.py
```

### Import errors?

```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

## 🤝 Contributing

Contributions welcome! Areas for improvement:

- [ ] Add more emotions
- [ ] Implement BERT-based classifier
- [ ] Multi-label emotion detection
- [ ] Real-time streaming inference
- [ ] Mobile app integration
- [ ] Browser extension
- [ ] API rate limiting
- [ ] User feedback collection

## 📝 License

MIT License - feel free to use for personal or commercial projects!

## 🙏 Acknowledgments

- **Meta AI** - LLaMA 3.1 70B Instruct model
- **Deepinfra** - Affordable LLM API hosting ($0.22 for 100K sentences!)
- **TensorFlow/Keras** - Deep learning framework
- **Gensim** - Word2Vec implementation
- **Flask** - Web framework

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**⭐ If you found this project helpful, please give it a star!**

---

## 🔬 Technical Deep Dive

### Why Word2Vec over BERT?

| Aspect          | Word2Vec | BERT    |
|-----------------|----------|---------|
| Training Time   | Minutes  | Hours   |
| Inference Speed | <10ms    | ~100ms  |
| Model Size      | ~30MB    | ~400MB  |
| Accuracy        | 85%+     | 90%+    |

**Decision**: Word2Vec provides the best speed/accuracy tradeoff for real-time applications.

### V5 Optimization Journey

1. **v1**: Single sentence generation → Repetitive, expensive ($3-4 per 100K)
2. **v2**: Template improvements → Better diversity, still costly
3. **v3**: 20 emotions added → More comprehensive
4. **v4**: Batch improvements → Some optimization
5. **v5**: Full batch optimization → ✅ **$0.22 per 100K!** (90% cost reduction!)

### Cost Breakdown

- **API Requests**: 5,960
- **Tokens Used**: 2.2M
- **Cost per Request**: $0.000038
- **Cost per Sentence**: $0.0000028
- **Total Cost**: $0.22

**Key Insight**: Batch generation (10 sentences per call) reduced costs by ~70%. Reduced over-generation (1.2x vs 1.5x) saved another ~20%.

---

Built with ❤️ and Python | Powered by LLaMA 3.1 70B 🦙
