# pylint: disable=too-many-locals
# pylint: disable-all

"""
high level support for doing this and that.
"""
import logging
import torch
from torchvision.transforms import ToTensor, Normalize, Compose
from torchvision.datasets import CIFAR10
from torch.utils.data import random_split, DataLoader
import random
import numpy as np
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ------------------------------- Dataset Preparation ------------------------------- #

def get_cifar(datapath: str = "./data"):
    """
    Download and return the CIFAR-10 dataset.
    """
    logging.info("Downloading CIFAR-10 dataset")
    transform = Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    trainset = CIFAR10(datapath, train=True, download=True, transform=transform)
    testset = CIFAR10(datapath, train=False, download=True, transform=transform)
    logging.info("CIFAR-10 dataset downloaded")
    return trainset, testset

def pixel_manipulation(image, epsilon=1):
    """
    Perform pixel manipulation on an image by adding random noise to simulate adversarial perturbation.
    """
    image = image.numpy()  # Convert image tensor to numpy array
    noise = np.random.normal(0, epsilon, image.shape)  # Gaussian noise
    perturbed_image = image + noise  # Add noise to the image
    perturbed_image = np.clip(perturbed_image, -1, 1)  # Clip pixel values to [-1, 1]
    return torch.tensor(perturbed_image)  # Convert back to tensor

def prepare_adversarial_data(train_subset, epsilon=1, mislabel_ratio=0.6):
    """
    Apply pixel manipulation and mislabel a portion of the data.
    """
    adversarial_data = []
    num_mislabel = int(len(train_subset) * mislabel_ratio)  # Number of samples to mislabel

    for idx, (image, label) in enumerate(train_subset):
        perturbed_image = pixel_manipulation(image, epsilon)  # Apply pixel manipulation

        if idx < num_mislabel:
            # Mislabel the data (change label to a random incorrect one)
            new_label = random.choice([l for l in range(10) if l != label])  # Ensure the new label is different
            adversarial_data.append((perturbed_image, new_label))
        else:
            adversarial_data.append((perturbed_image, label))  # Keep original label

    return adversarial_data

def prepare_adversarial_test_data(testset, epsilon=1):
    """
    Apply pixel manipulation to the entire test set.
    """
    adversarial_test_data = []
    for image, label in testset:
        perturbed_image = pixel_manipulation(image, epsilon)  # Apply pixel manipulation
        adversarial_test_data.append((perturbed_image, label))  # Keep the original label

    return adversarial_test_data

def preparedatasets2(num_clients: int, batch_size: int, val_ratio: float = 0.1, epsilon: float = 0.1, attack_clients_ratio: float = 0.2):
    """
    Partition the CIFAR-10 dataset among clients, applying adversarial attacks to a subset of clients.
    """
    logging.info(f"Preparing dataset for {num_clients} clients with batch size {batch_size} and validation ratio {val_ratio}")
    trainset, testset = get_cifar()

    num_images = len(trainset) // num_clients
    remainder = len(trainset) % num_clients

    logging.info(f"Each client will have approximately {num_images} images, with {remainder} images distributed to some clients")

    partition_lengths = [num_images] * num_clients
    for i in range(remainder):
        partition_lengths[i] += 1

    trainsets = random_split(trainset, partition_lengths, torch.Generator().manual_seed(2023))
    logging.info(f"Train dataset partitioned into {num_clients} subsets")

    # Determine which clients will get adversarial data
    adversarial_clients = []  # Hardcoded for demonstration; can be randomized
    logging.info(f"Adversarial attack will be applied to clients: {adversarial_clients}")

    trainloaders = []
    valloaders = []

    for idx, subset in enumerate(trainsets):
        logging.info(f"Current index is : {idx}")
        num_total = len(subset)
        num_val = int(val_ratio * num_total)
        num_train = num_total - num_val
        train_subset, val_subset = random_split(subset, [num_train, num_val], torch.Generator().manual_seed(2023))

        # Apply adversarial attack if needed
        if idx in adversarial_clients:
            logging.info(f"Client {idx}: Applying adversarial attack")
            train_subset = prepare_adversarial_data(train_subset, epsilon=epsilon)

        trainloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
        valloader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)

        trainloaders.append(trainloader)
        valloaders.append(valloader)
        logging.info(f"Client {idx}: {num_train} training samples, {num_val} validation samples")

    globaltrainloader= DataLoader(trainset, batch_size, num_workers=1)
    testloader = DataLoader(testset, batch_size=128)
    logging.info("Test dataset prepared")

    return trainloaders, valloaders, testloader, globaltrainloader

# ------------------------------- Visualization ------------------------------- #

def visualize_data(dataloader, num_samples=5):
    """
    Visualize a few samples from a dataloader.
    """
    for images, labels in dataloader:
        for i in range(num_samples):
            plt.imshow(images[i].permute(1, 2, 0))  # Convert to HWC format for RGB images
            plt.title(f"Label: {labels[i].item()}")
            plt.axis("off")
            plt.show()
        break

# ------------------------------- Model Evaluation ------------------------------- #

def evaluate_with_adversarial_test_data(model, testset, epsilon=0.1):
    """
    Evaluate the model on adversarial test data.
    """
    adversarial_test_data = prepare_adversarial_test_data(testset, epsilon)  # Prepare adversarial test data
    testloader = DataLoader(adversarial_test_data, batch_size=128)

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in testloader:
            output = model(images)
            _, predicted = torch.max(output, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    print(f'Accuracy on adversarial test set: {accuracy * 100:.2f}%')
    return accuracy

# Example usage
if __name__ == "__main__":
    # Assume you have a model and training loop elsewhere
    model = ...  # Your trained model
    testset = CIFAR10("./data", train=False, download=True, transform=Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]))  # Test dataset

    # Evaluate on adversarial test data
    evaluate_with_adversarial_test_data(model, testset, epsilon=0.1)
