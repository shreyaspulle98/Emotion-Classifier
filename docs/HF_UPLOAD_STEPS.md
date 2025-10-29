# 🚀 EXACT STEPS TO UPLOAD TO HUGGING FACE

Follow these steps **exactly** to upload your emotion classifier to Hugging Face Spaces.

---

## 📋 STEP 1: Create a Hugging Face Space

1. Go to https://huggingface.co/spaces
2. Click the **"Create new Space"** button (top right)
3. Fill in the form:
   - **Owner**: Your username
   - **Space name**: `emotion-classifier` (or any name you want)
   - **License**: MIT
   - **Select SDK**: Choose **Docker**
   - **Hardware**: CPU (Basic) - Free tier
   - **Visibility**: Public
4. Click **"Create Space"**

You'll be taken to your new Space page. It will be empty for now.

---

## 📋 STEP 2: Install Git LFS (Required for Large Files)

Your model files are large, so you need Git LFS.

**On macOS:**
```bash
brew install git-lfs
git lfs install
```

**On Windows:**
Download from: https://git-lfs.github.com/

**On Linux:**
```bash
sudo apt-get install git-lfs
git lfs install
```

---

## 📋 STEP 3: Clone Your Hugging Face Space

Replace `YOUR_USERNAME` with your actual Hugging Face username:

```bash
cd ~
git clone https://huggingface.co/spaces/YOUR_USERNAME/emotion-classifier
cd emotion-classifier
```

If asked for credentials:
- **Username**: Your HF username
- **Password**: Get a token from https://huggingface.co/settings/tokens (create a "Write" token)

---

## 📋 STEP 4: Copy Files to the Space

```bash
# Copy only the files needed for deployment
cp "/Users/shrey/Emotion Dataset Generator/README_HF.md" README.md
cp "/Users/shrey/Emotion Dataset Generator/Dockerfile" .
cp "/Users/shrey/Emotion Dataset Generator/requirements_hf.txt" requirements.txt
cp "/Users/shrey/Emotion Dataset Generator/app_hf.py" app.py
cp "/Users/shrey/Emotion Dataset Generator/.gitattributes" .

# Copy templates folder
cp -r "/Users/shrey/Emotion Dataset Generator/templates" .

# Copy models folder
cp -r "/Users/shrey/Emotion Dataset Generator/models" .
```

---

## 📋 STEP 5: Set Up Git LFS for Large Files

```bash
# Track large files with Git LFS
git lfs track "*.keras"
git lfs track "*.model"
git lfs track "*.pkl"

# Add the .gitattributes file
git add .gitattributes
```

---

## 📋 STEP 6: Add and Commit All Files

```bash
# Check what files you have
ls -la

# Should see:
# - README.md
# - Dockerfile
# - requirements.txt
# - app.py
# - .gitattributes
# - templates/ (folder)
# - models/ (folder)

# Add all files
git add .

# Commit
git commit -m "Initial upload: Emotion Classifier with Flask UI

- 10 emotion detection (88.6% accuracy)
- Beautiful web interface
- Word2Vec + Neural Network
- Docker deployment ready"
```

---

## 📋 STEP 7: Push to Hugging Face

```bash
# Push to Hugging Face
git push
```

This will upload all files, including large model files via Git LFS.

**Note**: The upload might take 5-10 minutes because of the large model files.

---

## 📋 STEP 8: Wait for Deployment

1. Go to your Space URL: `https://huggingface.co/spaces/YOUR_USERNAME/emotion-classifier`
2. You'll see "Building..." at the top
3. Wait 5-10 minutes for Docker to build
4. Once it says "Running", your app is live!

---

## ✅ STEP 9: Test Your Space

Visit: `https://huggingface.co/spaces/YOUR_USERNAME/emotion-classifier`

You should see your beautiful emotion classifier UI!

Try typing:
- "I'm so excited about this project!"
- "I miss you so much"
- "This is absolutely terrifying"

---

## 🔧 Troubleshooting

### Problem: "File too large" error

**Solution**: Make sure Git LFS is installed and tracking files:
```bash
git lfs install
git lfs track "*.keras"
git lfs track "*.model"
git add .gitattributes
git commit --amend --no-edit
git push --force
```

### Problem: Space won't build

**Solution**: Check the logs in your Space settings:
1. Go to your Space
2. Click "Settings" tab
3. Click "Logs"
4. Look for error messages

Common issues:
- Missing files (check you copied everything)
- Docker syntax error (check Dockerfile)
- Out of memory (upgrade to larger CPU tier)

### Problem: App builds but won't start

**Solution**: Check that:
- `app.py` is using port 7860 (or reads from `PORT` env var)
- All model files exist in `models/` folder
- `templates/index.html` exists

### Problem: Git authentication fails

**Solution**: Create a Hugging Face access token:
1. Go to https://huggingface.co/settings/tokens
2. Click "New token"
3. Name: "emotion-classifier-upload"
4. Type: "Write"
5. Click "Generate"
6. Use this token as your password when git asks

---

## 📊 Files You're Uploading

```
emotion-classifier/
├── README.md              # Space description (from README_HF.md)
├── Dockerfile             # Docker configuration
├── requirements.txt       # Python dependencies (from requirements_hf.txt)
├── app.py                 # Flask app (from app_hf.py)
├── .gitattributes         # Git LFS configuration
├── templates/
│   └── index.html        # Web UI
└── models/
    ├── word2vec.model    # Word2Vec embeddings (tracked by LFS)
    ├── best_model.keras  # Neural network (tracked by LFS)
    └── label_encoder.pkl # Label encoder (tracked by LFS)
```

---

## 🎯 Summary of Commands

```bash
# 1. Clone your space
cd ~
git clone https://huggingface.co/spaces/YOUR_USERNAME/emotion-classifier
cd emotion-classifier

# 2. Copy files
cp "/Users/shrey/Emotion Dataset Generator/README_HF.md" README.md
cp "/Users/shrey/Emotion Dataset Generator/Dockerfile" .
cp "/Users/shrey/Emotion Dataset Generator/requirements_hf.txt" requirements.txt
cp "/Users/shrey/Emotion Dataset Generator/app_hf.py" app.py
cp "/Users/shrey/Emotion Dataset Generator/.gitattributes" .
cp -r "/Users/shrey/Emotion Dataset Generator/templates" .
cp -r "/Users/shrey/Emotion Dataset Generator/models" .

# 3. Set up Git LFS
git lfs track "*.keras"
git lfs track "*.model"
git lfs track "*.pkl"

# 4. Commit and push
git add .
git commit -m "Initial upload: Emotion Classifier"
git push
```

---

## 🎉 You're Done!

Your emotion classifier will be live at:
**https://huggingface.co/spaces/YOUR_USERNAME/emotion-classifier**

Share this link with anyone to let them try your AI emotion detector!

---

**Need help?** Check the Hugging Face Spaces documentation: https://huggingface.co/docs/hub/spaces
