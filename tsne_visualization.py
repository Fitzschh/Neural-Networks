import numpy as np
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE

from model_io import load_model


M, b, M2, b2, OL, b3 = load_model("model3.2")

with open("images/t10k-images-idx3-ubyte", "rb") as file:
    images = np.frombuffer(file.read(), dtype=np.uint8, offset=16)

with open("images/t10k-labels-idx1-ubyte", "rb") as file:
    labels = np.frombuffer(file.read(), dtype=np.uint8, offset=8)

    