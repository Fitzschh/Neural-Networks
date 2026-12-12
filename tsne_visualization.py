import numpy as np
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE

from model_io import load_model


M, b, M2, b2, OL, b3 = load_model("model3.2")

with open("images/t10k-images-idx3-ubyte", "rb") as file:
    images = np.frombuffer(file.read(), dtype=np.uint8, offset=16)

with open("images/t10k-labels-idx1-ubyte", "rb") as file:
    labels = np.frombuffer(file.read(), dtype=np.uint8, offset=8)

num_images = 10000

images = images[:num_images * 784]
labels = labels[:num_images]

images = images.astype(np.float32) / 255.0

images = images.reshape(num_images, 784)

z = images @ M.T + b

a = np.maximum(0, z)

z2 = a @ M2.T + b2

a2 = np.maximum(0, z2)

tsne = TSNE(n_components=3, perplexity=30, learning_rate="auto", init="pca", max_iter=1000, random_state=42)

X_embedded = tsne.fit_transform(images)

fig = plt.figure(figsize=(12, 9))

ax = fig.add_subplot(111, projection="3d")

scatter = ax.scatter(X_embedded[:, 0], X_embedded[:, 1], X_embedded[:, 2], c=labels, cmap="tab10", s=12, alpha=0.7)

ax.set_title("MNIST 3D t-SNE Visualization (Model 3.2) w/ 10k Images Raw Inputs only")

ax.set_xlabel("t-SNE Dimension 1")
ax.set_ylabel("t-SNE Dimension 2")
ax.set_zlabel("t-SNE Dimension 3")

legend = ax.legend(*scatter.legend_elements(), title="Digit")

ax.add_artist(legend)

plt.tight_layout()

plt.savefig("graphs/mnist_tsne_3d_images_model3.2_10k_images_raw_inputs.png", dpi=300)

plt.show()