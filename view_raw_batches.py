import pickle
import numpy as np
import matplotlib.pyplot as plt

# Load one batch file directly
with open("data/cifar-10-batches-py/data_batch_1", "rb") as f:
    batch = pickle.load(f, encoding="bytes")

# Load the human-readable class names
with open("data/cifar-10-batches-py/batches.meta", "rb") as f:
    meta = pickle.load(f, encoding="bytes")
    label_names = [name.decode("utf-8") for name in meta[b"label_names"]]

images = batch[b"data"]        # shape: (10000, 3072) - flattened RGB pixels
labels = batch[b"labels"]      # 10000 labels (0-9)

# Reshape and show the first 10 images
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    img = images[i].reshape(3, 32, 32).transpose(1, 2, 0)  # to height x width x channel
    ax.imshow(img)
    ax.set_title(label_names[labels[i]], fontsize=9)
    ax.axis('off')
plt.tight_layout()
plt.savefig("cifar10_sample.png", dpi=150)
plt.show()
print("Saved -> cifar10_sample.png")