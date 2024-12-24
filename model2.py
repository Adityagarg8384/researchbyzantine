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
    def __init__(self, num_classes: int)-> None:

        super(SmallCNN, self).__init__()

        self.conv1= nn.Conv2d(1, 8, 3)
        self.pool= nn.MaxPool2d(2, 2) 
        self.conv2= nn.Conv2d(8, 16, 3)
        self.fc1= nn.Linear(16*5*5, 64)
        self.fc2= nn.Linear(64, num_classes)

    def forward(self, x:torch.Tensor)-> torch.Tensor:

        x= self.pool(F.relu(self.conv1(x)))
        x= self.pool(F.relu(self.conv2(x)))

        x=x.view(-1, 16*5*5)

        x= F.relu(self.fc1(x))
        x= self.fc2(x)
        return x

def train(net: nn.Module, trainloader: DataLoader, optimizer: torch.optim.Optimizer, epochs: int, device: str):
    criterion= torch.nn.CrossEntropyLoss()
    net.train()
    net.to(device)
    # gradients=[]
    print("started")
    # accumulated_gradients=None
    for epoch in range(1):
        running_loss= 0.0
        print("Starting the epoch")
        for i, (images, labels) in enumerate(trainloader, 0):
            images, labels= images.to(device).float(), labels.to(device)
            optimizer.zero_grad()
            outputs= net(images)
            loss= criterion(outputs, labels)
            loss.backward()

            # if accumulated_gradients is None:
            #     accumulated_gradients = {name: param.grad.clone() for name, param in net.named_parameters()}
            # else:
            #     for name, param in accumulated_gradients.items():
            #         if param.grad is not None:
            #             accumulated_gradients[name] += param.grad 

            optimizer.step()

            running_loss+= loss.item()

            if i%100==99:
                logging.info(f"[Epoch {epoch + 1}, Batch {i + 1}] loss: {running_loss / 100:.3f}")
                running_loss=0.0
            
    logging.info("Finished training")
    # return accumulated_gradients

def test(net: nn.Module, testloader: DataLoader, device: str)-> Tuple[float, float]:
    logging.info("Starting evaluation")
    criterion= torch.nn.CrossEntropyLoss()
    correct, total, loss= 0, 0, 0.0
    net.eval()
    net.to(device)


    for data in testloader:
        images, labels= data[0].to(device).float(), data[1].to(device)
        outputs= net(images)
        batch_loss = criterion(outputs, labels)
        loss += batch_loss.item()
        batch_loss.backward()

        
        _, predicted= torch.max(outputs.data, 1)
        total+= labels.size(0)
        correct+= (predicted==labels).sum().item()
    
    accuracy= correct/total
    logging.info(f"Test loss: {loss:.3f}, Accuracy: {accuracy:.3f}")
    logging.info(f"Correct: {correct} Error: {total-correct}")
    return loss, accuracy, 

def models_to_parameters(model: nn.Module):
    from flwr.common.parameter import ndarrays_to_parameters
    ndarrays = [val.cpu().numpy() for _, val in model.state_dict().items()]
    parameters = ndarrays_to_parameters(ndarrays)
    logging.info("Extracting parameters")
    return parameters
