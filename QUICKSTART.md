# ⚡ Quick Start Guide

Get the emotion classifier running in 5 minutes!

## 🎯 For Users (Just Want to Use the App)

### Step 1: Install Dependencies

```bash
# Clone repository
git clone <your-repo-url>
cd "Emotion Dataset Generator"

# Install Python packages
pip install -r requirements.txt

# Download NLTK data
python3 -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### Step 2: Run the App

```bash
python3 app.py
```

### Step 3: Open in Browser

Visit **http://localhost:3000**

That's it! Start typing to detect emotions! 🎉

---

## 🔬 For Developers (Want to Train Your Own Models)

### Full Pipeline

```bash
# 1. Generate dataset (requires Deepinfra API key)
# Edit generate_dataset.py and add your API key
python3 generate_dataset.py

# 2. Explore data
python3 01.explore_data.py

# 3. Preprocess text
python3 02.preprocess_data.py

# 4. Train Word2Vec embeddings
python3 03.train_word2vec.py

# 5. Train neural network classifier
python3 04.train_classifier.py

# 6. Evaluate model performance
python3 05.evaluate_model.py

# 7. Test predictions
python3 06.predict.py

# 8. Run web app
python3 app.py
```

**Time Required:**
- Dataset generation: 6-10 hours
- Training pipeline: 10-15 minutes
- Total: ~7-10 hours

**Cost:**
- Dataset generation: $4-6 (Deepinfra API)
- Training: Free (local)

---

## 🚀 Quick Deploy to Hugging Face

### Option 1: Gradio (Recommended)

```bash
# Install gradio
pip install gradio

# Create app_gradio.py (see DEPLOYMENT.md)

# Run locally
python3 app_gradio.py

# Deploy to HF Spaces
# 1. Create space at huggingface.co
# 2. Push files to space repo
# 3. Auto-deploys!
```

### Option 2: Flask (This App)

```bash
# Already done! Just push to HF Spaces
# Set SDK to "Docker" and include Dockerfile
```

---

## 📦 What's Included

### Pre-trained Models (in `models/`)
- `word2vec.model` - 300-dim word embeddings (~30MB)
- `best_model.keras` - Neural network classifier (~445KB)
- `label_encoder.pkl` - Emotion label encoder

### Trained Dataset
- `data/emotion_dataset_100k.csv` - Raw 100K sentences
- `data/emotion_dataset_100k_clean.csv` - Preprocessed version

### Web Application
- `app.py` - Flask backend
- `templates/index.html` - Beautiful frontend UI

---

## 🎨 Customization

### Change Emotions

Edit `generate_dataset.py`:
```python
emotions = [
    "happiness",
    "sadness",
    # Add your emotions here
]
```

### Adjust Model Architecture

Edit `04.train_classifier.py`:
```python
model = keras.Sequential([
    layers.Dense(256, activation='relu'),  # Larger layer
    layers.Dropout(0.5),                   # More dropout
    # ... customize architecture
])
```

### Change UI Colors

Edit `templates/index.html`:
```css
body {
    background: linear-gradient(135deg, #YOUR_COLOR1, #YOUR_COLOR2);
}
```

---

## 🐛 Common Issues

### "Models not found"
**Solution**: Ensure `models/` directory exists with all files, or run training scripts

### "NLTK punkt not found"
**Solution**: Run `python3 -c "import nltk; nltk.download('punkt')"`

### "Port 3000 already in use"
**Solution**: Change port in `app.py`: `app.run(port=5000)`

### "TensorFlow errors"
**Solution**: Reinstall TensorFlow: `pip install tensorflow==2.12.0 --force-reinstall`

---

## 📊 Expected Performance

- **Accuracy**: 85-90% on test set
- **Inference Speed**: <10ms per sentence
- **Model Size**: ~30MB total
- **Memory Usage**: ~500MB RAM

---

## 🎓 Learn More

- [Full README](README.md) - Complete documentation
- [Deployment Guide](DEPLOYMENT.md) - Deploy to production
- [Technical Deep Dive](README.md#-technical-deep-dive) - Architecture details

---

## 🤝 Need Help?

- Open an issue on GitHub
- Check [Troubleshooting](DEPLOYMENT.md#-troubleshooting)
- Email: your-email@example.com

---

**Happy coding! 🎉**
