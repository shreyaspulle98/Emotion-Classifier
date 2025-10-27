# 🚀 Upload Guide - GitHub & Hugging Face

Complete guide to upload your Emotion Classifier to GitHub and Hugging Face.

## 📋 Pre-Upload Checklist

✅ Code cleaned up (removed test files, demos, etc.)
✅ `.gitignore` configured
✅ `LICENSE` file added (MIT)
✅ `README.md` comprehensive
✅ Models trained and saved
✅ App tested and working

## 📤 Part 1: Upload to GitHub

### Step 1: Check Git Status

```bash
cd "/Users/shrey/Emotion Dataset Generator"
git status
```

### Step 2: Add All Files

```bash
# Add all files
git add .

# Check what will be committed
git status
```

### Step 3: Commit Changes

```bash
git commit -m "Complete emotion classifier with web UI

- 10 emotion detection (88.6% validation accuracy)
- Beautiful Flask web interface
- Word2Vec + Neural Network architecture
- Trained on 100K LLM-generated sentences
- Complete training pipeline
- Deployment ready"
```

### Step 4: Create GitHub Repository

1. Go to https://github.com/new
2. Repository name: `emotion-classifier` (or your choice)
3. Description: "AI-powered emotion detection from text with beautiful web UI"
4. Make it **Public**
5. DON'T initialize with README (you already have one)
6. Click "Create repository"

### Step 5: Push to GitHub

```bash
# Add remote (replace YOUR_USERNAME with your GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/emotion-classifier.git

# Push to GitHub
git branch -M main
git push -u origin main
```

### Step 6: Set up Git LFS for Large Files (Optional)

If your models/data are >100MB, use Git LFS:

```bash
# Install Git LFS
# macOS: brew install git-lfs
# Windows: Download from git-lfs.github.com

# Initialize Git LFS
git lfs install

# Track large files
git lfs track "*.keras"
git lfs track "*.model"
git lfs track "*.csv"

# Commit LFS config
git add .gitattributes
git commit -m "Configure Git LFS for large files"
git push
```

---

## 🤗 Part 2: Upload to Hugging Face

### Option A: Using Hugging Face Hub (Recommended)

#### Step 1: Install Hugging Face CLI

```bash
pip install huggingface-hub
```

#### Step 2: Login to Hugging Face

```bash
# Login (will open browser for authentication)
huggingface-cli login
```

#### Step 3: Create Space on Hugging Face

1. Go to https://huggingface.co/spaces
2. Click "Create new Space"
3. Name: `emotion-classifier`
4. License: MIT
5. SDK: **Gradio** or **Docker**
6. Hardware: CPU (Basic) - Free
7. Click "Create Space"

#### Step 4: Clone the Space

```bash
# Clone your space
git clone https://huggingface.co/spaces/YOUR_USERNAME/emotion-classifier
cd emotion-classifier
```

#### Step 5: Copy Files

```bash
# Copy all files from your project
cp -r "/Users/shrey/Emotion Dataset Generator"/* .

# Don't copy .git folder
rm -rf .git
git init
```

#### Step 6: Create Hugging Face-Specific Files

Create `app.py` (already done!) or convert to Gradio:

**Option 1: Keep Flask (requires Docker)**

Create `Dockerfile`:
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

COPY . .

CMD ["python", "app.py"]
```

**Option 2: Convert to Gradio (easier)**

Create `app_gradio.py`:
```python
import gradio as gr
# ... (see DEPLOYMENT.md for full Gradio code)
```

#### Step 7: Push to Hugging Face

```bash
git add .
git commit -m "Initial upload: Emotion Classifier"
git push
```

Your Space will auto-deploy at: `https://huggingface.co/spaces/YOUR_USERNAME/emotion-classifier`

### Option B: Manual Upload via Web Interface

1. Go to your Space on HF
2. Click "Files and versions"
3. Click "Add file" → "Upload files"
4. Drag and drop all your files
5. Commit changes

---

## 🎨 Part 3: Upload Dataset to Hugging Face

### Step 1: Create Dataset Repository

1. Go to https://huggingface.co/new-dataset
2. Name: `emotion-dataset-100k`
3. License: MIT
4. Make it Public
5. Click "Create dataset"

### Step 2: Upload Dataset

```bash
# Install datasets library
pip install datasets

# Create upload script
python3 << 'EOF'
from datasets import load_dataset, DatasetDict
from huggingface_hub import login

# Login
login()

# Load your CSV
dataset = load_dataset('csv', data_files='data/emotion_dataset_100k_clean.csv')

# Push to hub
dataset.push_to_hub("YOUR_USERNAME/emotion-dataset-100k")
EOF
```

Or manually upload via web interface.

---

## 📊 What Gets Uploaded Where

### GitHub (Code Repository)
✅ All Python scripts (01-06.py, app.py)
✅ Documentation (README, QUICKSTART, DEPLOYMENT)
✅ Requirements.txt
✅ Templates (HTML/CSS)
✅ Small visualization PNGs
⚠️ Models (if <100MB) or use Git LFS
⚠️ Data CSVs (if <100MB) or link to HF dataset

### Hugging Face Space (Live Demo)
✅ app.py (Flask or Gradio)
✅ requirements.txt
✅ Templates
✅ Trained models
✅ README (will show on space page)
❌ Training scripts (not needed for demo)
❌ Large datasets (link to separate dataset repo)

### Hugging Face Dataset (Data Only)
✅ emotion_dataset_100k_clean.csv
✅ Dataset card (README)
✅ Metadata
❌ Code (goes in Space or GitHub)

---

## 🔗 Final Checklist

After uploading, update these links:

### In README.md:
```markdown
## Live Demo
Try it: https://huggingface.co/spaces/YOUR_USERNAME/emotion-classifier

## Dataset
Dataset: https://huggingface.co/datasets/YOUR_USERNAME/emotion-dataset-100k

## Code
GitHub: https://github.com/YOUR_USERNAME/emotion-classifier
```

### Test Everything:
1. ✅ GitHub repo loads correctly
2. ✅ README displays properly
3. ✅ Hugging Face Space deploys
4. ✅ App runs on HF Space
5. ✅ Dataset loads from HF
6. ✅ All links work

---

## 🎯 Quick Commands Reference

```bash
# GitHub
cd "/Users/shrey/Emotion Dataset Generator"
git add .
git commit -m "Your message"
git push origin main

# Hugging Face
git clone https://huggingface.co/spaces/YOUR_USERNAME/emotion-classifier
cd emotion-classifier
# ... copy files ...
git add .
git commit -m "Update"
git push
```

---

## 🆘 Troubleshooting

### "File too large" error
Use Git LFS:
```bash
git lfs track "*.keras"
git lfs track "*.model"
git add .gitattributes
git commit -m "Add LFS tracking"
```

### Hugging Face Space won't start
- Check logs in Space settings
- Verify requirements.txt has all dependencies
- Ensure app.py loads without errors
- Check port (HF uses 7860 by default)

### Models not loading on HF
- Ensure models are committed and pushed
- Check file paths are relative, not absolute
- Verify models are compatible with TensorFlow version

---

**Ready to upload? Follow the steps above!** 🚀
