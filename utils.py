ls.py
import os
from PIL import Image
import numpy as np
from tensorflow.keras.applications import mobilenet_v2
from tensorflow.keras.preprocessing import image as kp_image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# Histogramme RGB (normalisé)
def compute_color_histogram(img_path, bins=32):
img = Image.open(img_path).convert('RGB')
arr = np.array(img)
# trois canaux
hists = []
for i in range(3):
hist, _ = np.histogram(arr[..., i], bins=bins, range=(0, 256))
hists.append(hist.astype(float))
hist = np.concatenate(hists)
# normaliser
hist /= (hist.sum() + 1e-9)
return hist


# Embedding avec MobileNetV2
_model = None
def get_model():
global _model
if _model is None:
_model = mobilenet_v2.MobileNetV2(include_top=False, pooling='avg', weights='imagenet')
return _model


def compute_embedding(img_path, target_size=(224,224)):
model = get_model()
img = kp_image.load_img(img_path, target_size=target_size)
x = kp_image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = preprocess_input(x)
emb = model.predict(x)
emb = emb.flatten()
# normaliser l'embedding
norm = np.linalg.norm(emb)
if norm>0:
emb = emb / norm
return emb


# Similarités cosinus
from sklearn.metrics.pairwise import cosine_similarity


def find_most_similar(query_emb, all_embs, top_k=5):
sims = cosine_similarity(query_emb.reshape(1, -1), all_embs).flatten()
idx = np.argsort(-sims)[:top_k]
return idx, sims[idx]