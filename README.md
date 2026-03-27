# Image Similarity using ResNet50

## 📌 Description
This project aims to find similar images using deep learning techniques. 
We use a pre-trained ResNet50 model to extract image features (embeddings), 
then compute similarity between images using cosine similarity.

## 🧠 Model
- ResNet50 (pre-trained on ImageNet)
- Feature extraction (no training)

## ⚙️ Technologies
- Python
- TensorFlow / Keras or PyTorch
- NumPy
- OpenCV

## 🚀 Features
- Image preprocessing
- Feature extraction using ResNet50
- Similarity computation using cosine similarity
- Fast image search

## 📊 How it works
1. Load images
2. Preprocess images (resize, normalize)
3. Extract features using ResNet50
4. Compute cosine similarity between embeddings
5. Return most similar images

## ▶️ How to run
```bash
pip install -r requirements.txt
python app.py
