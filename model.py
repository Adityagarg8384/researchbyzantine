# pylint: disable=too-many-locals
# pylint: disable-all

"""
High level support for doing this and that.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Tuple

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SmallCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        """
        Initialize the SmallCNN model.

        Args:
            num_classes (int): Number of output classes for classification.
        """
        super(SmallCNN, self).__init__()
        # A smaller CNN model with fewer layers
        self.conv1 = nn.Conv2d(1, 8, 3)  # 1 input channel, 8 output channels, 3x3 kernel
        self.pool = nn.MaxPool2d(2, 2)   # Max pooling with 2x2 kernel
        self.conv2 = nn.Conv2d(8, 16, 3)  # 8 input channels, 16 output channels, 3x3 kernel
        self.fc1 = nn.Linear(16 * 5 * 5, 64)  # Fully connected layer
        self.fc2 = nn.Linear(64, num_classes)  # Output layer (num_classes classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the model.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width).

        Returns:
            torch.Tensor: Output predictions from the network.
        """
        # Apply convolutional layers with ReLU activation and pooling
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        
        # Flatten the tensor for the fully connected layers
        print("The size is ",x.shape)

        x = x.view(-1, 16 * 5* 5)
        
        # Fully connected layers with ReLU activation
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def train(net: nn.Module, trainloader: DataLoader, optimizer: torch.optim.Optimizer, epochs: int, device: str):
    logging.info("Starting training")
    criterion = torch.nn.CrossEntropyLoss()
    net.train()
    net.to(device)
    
    for epoch in range(epochs):
        running_loss = 0.0
        for i, (images, labels) in enumerate(trainloader, 0):
            images, labels = images.to(device).float(), labels.to(device)
            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # Print statistics
            running_loss += loss.item()
            if i % 100 == 99:  # Print every 100 mini-batches
                logging.info(f"[Epoch {epoch + 1}, Batch {i + 1}] loss: {running_loss / 100:.3f}")
                running_loss = 0.0
    logging.info("Finished training")

def test(net: nn.Module, testloader: DataLoader, device: str) -> Tuple[float, float]:
    logging.info("Starting evaluation")
    criterion = torch.nn.CrossEntropyLoss()
    correct, total, loss = 0, 0, 0.0
    net.eval()
    net.to(device)
    
    with torch.no_grad():
        for data in testloader:
            images, labels = data[0].to(device).float(), data[1].to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = correct / total
    logging.info(f"Test loss: {loss:.3f}, Accuracy: {accuracy:.3f}")
    return loss, accuracy

def models_to_parameters(model: nn.Module):
    from flwr.common.parameter import ndarrays_to_parameters
    ndarrays = [val.cpu().numpy() for _, val in model.state_dict().items()]
    parameters = ndarrays_to_parameters(ndarrays)
    logging.info("Extracting parameters")
    return parameters
