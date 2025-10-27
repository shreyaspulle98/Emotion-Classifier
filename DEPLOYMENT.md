# 🚀 Deployment Guide - How Am I Feeling?

Complete guide for deploying the Emotion Classifier app to various platforms.

## 📋 Prerequisites

Before deploying, ensure:
- ✅ All models are trained (`models/` directory contains all `.keras` and `.pkl` files)
- ✅ Dependencies are listed in `requirements.txt`
- ✅ `templates/index.html` exists
- ✅ App works locally (`python3 app.py`)

## 🖥️ Local Development

### Quick Start

```bash
# Navigate to project
cd "Emotion Dataset Generator"

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python3 -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

# Run the app
python3 app.py
```

Visit **http://localhost:3000** in your browser.

### Testing the API

```bash
# Test health endpoint
curl http://localhost:3000/health

# Test emotion analysis
curl -X POST http://localhost:3000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "I am so excited about this project!"}'
```

## 🌐 Production Deployment Options

### Option 1: Hugging Face Spaces (Recommended)

**Best for**: Free hosting, ML projects, easy setup

#### Step 1: Prepare Repository

```bash
# Create .gitignore if not exists
echo "venv/" >> .gitignore
echo "__pycache__/" >> .gitignore
echo "*.pyc" >> .gitignore
echo ".DS_Store" >> .gitignore
```

#### Step 2: Create Hugging Face Space

1. Go to https://huggingface.co/spaces
2. Click "Create new Space"
3. Choose **Gradio** or **Streamlit** SDK (we'll use Gradio)
4. Name: `how-am-i-feeling`
5. License: MIT

#### Step 3: Convert to Gradio (Alternative UI)

Create `app_gradio.py`:

```python
import gradio as gr
import pandas as pd
import numpy as np
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
from tensorflow import keras
import pickle
import re

# Load models
w2v_model = Word2Vec.load('models/word2vec.model')
classifier = keras.models.load_model('models/best_model.keras')
with open('models/label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

vector_size = w2v_model.wv.vector_size

def preprocess_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    harmful_punctuation = '"#$%&()*+-/:;<=>@[\\]^_`{|}~'
    text = text.translate(str.maketrans('', '', harmful_punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def sentence_to_vector(sentence):
    words = word_tokenize(sentence.lower())
    word_vectors = [w2v_model.wv[word] for word in words if word in w2v_model.wv]
    if len(word_vectors) == 0:
        return np.zeros(vector_size)
    return np.mean(word_vectors, axis=0)

def predict_emotion(text):
    cleaned = preprocess_text(text)
    if len(cleaned) == 0:
        return "Unable to process empty text"

    vector = sentence_to_vector(cleaned).reshape(1, -1)
    probs = classifier.predict(vector, verbose=0)[0]

    # Get top 5
    top_indices = np.argsort(probs)[-5:][::-1]

    result = {}
    for idx in top_indices:
        emotion = label_encoder.inverse_transform([idx])[0]
        confidence = float(probs[idx])
        result[emotion.capitalize()] = confidence

    return result

# Create Gradio interface
demo = gr.Interface(
    fn=predict_emotion,
    inputs=gr.Textbox(
        lines=5,
        placeholder="Type your text here... How are you feeling?",
        label="Your Text"
    ),
    outputs=gr.Label(num_top_classes=5, label="Detected Emotions"),
    title="🎭 How Am I Feeling?",
    description="AI-powered emotion detection using Word2Vec + Neural Networks. Enter your text to discover the emotions!",
    examples=[
        ["I am so excited about the weekend! Can't wait to see everyone!"],
        ["I miss my family and feel so alone in this new city."],
        ["I love spending time with you. You make everything better."],
        ["I'm really worried about the exam tomorrow. What if I fail?"],
        ["Today has been absolutely wonderful! Everything went perfectly!"]
    ],
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
```

#### Step 4: Upload to Hugging Face

```bash
# Install git-lfs (required for large model files)
git lfs install

# Clone your space
git clone https://huggingface.co/spaces/YOUR_USERNAME/how-am-i-feeling
cd how-am-i-feeling

# Copy files
cp -r /path/to/project/* .

# Track large files with git-lfs
git lfs track "*.keras"
git lfs track "*.model"

# Commit and push
git add .
git commit -m "Initial deployment"
git push
```

Your app will be live at: `https://huggingface.co/spaces/YOUR_USERNAME/how-am-i-feeling`

---

### Option 2: Heroku

**Best for**: Simple web apps, good free tier

#### Step 1: Create Procfile

```
web: gunicorn app:app --bind 0.0.0.0:$PORT
```

#### Step 2: Update requirements.txt

Add:
```
gunicorn>=21.0.0
```

#### Step 3: Deploy

```bash
# Install Heroku CLI
# macOS: brew install heroku/brew/heroku
# Windows: Download from heroku.com

# Login
heroku login

# Create app
heroku create how-am-i-feeling

# Deploy
git push heroku main

# Open app
heroku open
```

**Note**: Heroku's free tier may struggle with the model size (~30MB). Consider using paid dyno.

---

### Option 3: Render.com

**Best for**: Free hosting with better performance than Heroku

#### Step 1: Create `render.yaml`

```yaml
services:
  - type: web
    name: how-am-i-feeling
    env: python
    buildCommand: "pip install -r requirements.txt && python -c 'import nltk; nltk.download(\"punkt\")'"
    startCommand: "gunicorn app:app --bind 0.0.0.0:$PORT"
    envVars:
      - key: PYTHON_VERSION
        value: 3.9.0
```

#### Step 2: Deploy

1. Go to https://render.com
2. Connect GitHub repository
3. Select "Web Service"
4. Choose your repo
5. Render will auto-detect `render.yaml`
6. Click "Create Web Service"

---

### Option 4: Railway.app

**Best for**: Quick deployments, great developer experience

#### Step 1: Deploy

```bash
# Install Railway CLI
npm install -g railway

# Login
railway login

# Initialize project
railway init

# Deploy
railway up
```

Or deploy via web:
1. Go to https://railway.app
2. Click "New Project" → "Deploy from GitHub repo"
3. Select your repository
4. Railway auto-detects Python and deploys

---

### Option 5: Google Cloud Run

**Best for**: Scalable, pay-per-use, containerized deployment

#### Step 1: Create Dockerfile

```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK data
RUN python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

# Copy application files
COPY . .

# Expose port
ENV PORT=8080
EXPOSE 8080

# Run application
CMD exec gunicorn --bind :$PORT --workers 1 --threads 8 --timeout 0 app:app
```

#### Step 2: Deploy to Cloud Run

```bash
# Install gcloud CLI
# https://cloud.google.com/sdk/docs/install

# Login
gcloud auth login

# Set project
gcloud config set project YOUR_PROJECT_ID

# Build and deploy
gcloud run deploy how-am-i-feeling \
  --source . \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi
```

---

### Option 6: AWS Elastic Beanstalk

**Best for**: AWS infrastructure, enterprise deployments

#### Step 1: Create `.ebextensions/python.config`

```yaml
option_settings:
  aws:elasticbeanstalk:container:python:
    WSGIPath: app:app
```

#### Step 2: Deploy

```bash
# Install EB CLI
pip install awsebcli

# Initialize
eb init -p python-3.9 how-am-i-feeling

# Create environment
eb create how-am-i-feeling-env

# Deploy
eb deploy

# Open
eb open
```

---

## 🔧 Environment Variables

For sensitive configuration, use environment variables:

### Create `.env` file (don't commit!)

```bash
FLASK_ENV=production
SECRET_KEY=your-secret-key-here
MAX_CONTENT_LENGTH=16777216  # 16MB
```

### Update `app.py`

```python
import os
from dotenv import load_dotenv

load_dotenv()

app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-key')
app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('MAX_CONTENT_LENGTH', 16777216))
```

---

## 📊 Performance Optimization

### 1. Model Loading

Cache models on startup (already done in `app.py`)

### 2. Add Caching

```python
from functools import lru_cache

@lru_cache(maxsize=1000)
def predict_emotion_cached(text):
    return predict_emotion(text)
```

### 3. Use Production WSGI Server

Replace Flask dev server with Gunicorn:

```bash
gunicorn app:app --workers 4 --bind 0.0.0.0:3000
```

### 4. Enable Compression

```python
from flask_compress import Compress

app = Flask(__name__)
Compress(app)
```

Add to requirements.txt:
```
flask-compress>=1.13
```

---

## 🔒 Security Best Practices

### 1. Rate Limiting

```python
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"]
)

@app.route('/analyze', methods=['POST'])
@limiter.limit("10 per minute")
def analyze():
    # ...
```

### 2. Input Validation

```python
MAX_TEXT_LENGTH = 5000

@app.route('/analyze', methods=['POST'])
def analyze():
    text = data.get('text', '')

    if len(text) > MAX_TEXT_LENGTH:
        return jsonify({'error': 'Text too long'}), 400
```

### 3. CORS (if needed for API)

```python
from flask_cors import CORS

CORS(app, resources={r"/analyze": {"origins": "https://yourdomain.com"}})
```

---

## 📈 Monitoring

### Health Check Endpoint

Already included in `app.py`:

```python
@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy',
        'models_loaded': MODELS_LOADED
    })
```

### Logging

```python
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@app.route('/analyze', methods=['POST'])
def analyze():
    logger.info(f"Received request from {request.remote_addr}")
    # ...
```

---

## 🧪 Testing Before Deployment

### Run Local Tests

```bash
# Test health endpoint
curl http://localhost:3000/health

# Test prediction
curl -X POST http://localhost:3000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "I am so happy today!"}'

# Load test (install apache-bench)
ab -n 100 -c 10 http://localhost:3000/
```

---

## 🎯 Deployment Checklist

- [ ] All dependencies in `requirements.txt`
- [ ] Models trained and saved in `models/`
- [ ] Environment variables configured
- [ ] Static files (templates/index.html) present
- [ ] `.gitignore` configured (exclude venv, __pycache__)
- [ ] Health check endpoint working
- [ ] Error handling implemented
- [ ] Tested locally on port 3000
- [ ] README updated with deployment URL
- [ ] Security measures implemented (rate limiting, input validation)
- [ ] Monitoring/logging configured

---

## 🚨 Troubleshooting

### Models not loading on deployment

**Problem**: File paths incorrect or models missing

**Solution**:
```bash
# Ensure models are committed (remove from .gitignore if needed)
git lfs track "*.keras"
git lfs track "*.model"
git add models/
git commit -m "Add trained models"
```

### Out of memory errors

**Problem**: Server has insufficient RAM

**Solution**:
- Upgrade to larger instance
- Use model quantization
- Reduce batch size

### Slow predictions

**Problem**: Single-threaded execution

**Solution**:
```bash
# Use multiple Gunicorn workers
gunicorn app:app --workers 4 --threads 2
```

### NLTK data not found

**Problem**: punkt tokenizer not downloaded

**Solution**:
```python
# Add to app.py startup
import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
```

---

## 📚 Additional Resources

- [Flask Deployment Options](https://flask.palletsprojects.com/en/2.3.x/deploying/)
- [Hugging Face Spaces Docs](https://huggingface.co/docs/hub/spaces)
- [Gunicorn Documentation](https://docs.gunicorn.org/)
- [Docker Best Practices](https://docs.docker.com/develop/dev-best-practices/)

---

**Need help?** Open an issue on GitHub or contact [your-email@example.com]

**Ready to deploy?** Choose a platform above and follow the steps!
