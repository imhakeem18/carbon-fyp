import torchvision

print("Downloading CIFAR-10...")
torchvision.datasets.CIFAR10(root="./data", train=True, download=True)
torchvision.datasets.CIFAR10(root="./data", train=False, download=True)
print("Done. Saved to ./data/cifar-10-batches-py/")