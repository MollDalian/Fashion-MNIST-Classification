"""Fashion-MNIST classification with a small CNN in PyTorch.

Trains a two-layer convolutional network with batch normalisation and saves
sample images and the training curves to images/.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures without opening a window

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision.datasets as dsets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMAGE_DIR = ROOT / "images"

IMAGE_SIZE = 16
BATCH_SIZE = 100
LEARNING_RATE = 0.1
EPOCHS = 5
SEED = 0

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


class CNNBatchNorm(nn.Module):
    """Two convolution blocks followed by one fully connected layer."""

    def __init__(self, out_1=16, out_2=32, number_of_classes=10):
        super().__init__()
        self.cnn1 = nn.Conv2d(1, out_1, kernel_size=5, padding=2)
        self.conv1_bn = nn.BatchNorm2d(out_1)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2)
        self.cnn2 = nn.Conv2d(out_1, out_2, kernel_size=5, padding=2)
        self.conv2_bn = nn.BatchNorm2d(out_2)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2)
        self.fc1 = nn.Linear(out_2 * 4 * 4, number_of_classes)
        self.bn_fc1 = nn.BatchNorm1d(number_of_classes)

    def forward(self, x):
        x = self.maxpool1(torch.relu(self.conv1_bn(self.cnn1(x))))
        x = self.maxpool2(torch.relu(self.conv2_bn(self.cnn2(x))))
        x = x.view(x.size(0), -1)
        return self.bn_fc1(self.fc1(x))


def load_data():
    transform = transforms.Compose(
        [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor()])
    train = dsets.FashionMNIST(DATA_DIR, train=True, transform=transform,
                               download=True)
    val = dsets.FashionMNIST(DATA_DIR, train=False, transform=transform,
                             download=True)
    return train, val


def plot_samples(dataset, count=3):
    fig, axes = plt.subplots(1, count, figsize=(3 * count, 3))
    for i, ax in enumerate(axes):
        image, label = dataset[i]
        ax.imshow(image.squeeze().numpy(), cmap="gray")
        ax.set_title(CLASS_NAMES[label])
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "samples.png", dpi=120)
    plt.close(fig)


def train_model(model, train_loader, val_loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    costs, accuracies = [], []

    for epoch in range(EPOCHS):
        model.train()
        cost = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            cost += loss.item()

        model.eval()
        with torch.no_grad():
            correct = sum((model(x).argmax(1) == y).sum().item()
                          for x, y in val_loader)

        accuracy = correct / len(val_loader.dataset)
        costs.append(cost)
        accuracies.append(accuracy)
        print(f"Epoch {epoch + 1}/{EPOCHS} - cost: {cost:.4f} - "
              f"validation accuracy: {accuracy:.4f}")

    return costs, accuracies


def plot_curves(costs, accuracies):
    epochs = range(1, len(costs) + 1)
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(epochs, costs, color="tab:red", marker="o")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cost", color="tab:red")
    ax1.set_xticks(list(epochs))

    ax2 = ax1.twinx()
    ax2.plot(epochs, accuracies, color="tab:blue", marker="o")
    ax2.set_ylabel("Validation accuracy", color="tab:blue")

    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "training_curves.png", dpi=120)
    plt.close(fig)


def main():
    torch.manual_seed(SEED)
    IMAGE_DIR.mkdir(exist_ok=True)

    train, val = load_data()
    plot_samples(val)

    model = CNNBatchNorm()
    costs, accuracies = train_model(
        model,
        DataLoader(train, batch_size=BATCH_SIZE),
        DataLoader(val, batch_size=BATCH_SIZE),
    )
    plot_curves(costs, accuracies)


if __name__ == "__main__":
    main()
