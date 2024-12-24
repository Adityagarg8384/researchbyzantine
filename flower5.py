# pylint: disable=too-many-locals
# pylint: disable-all

"""
high level support for doing this and that.
"""

import logging
from collections import OrderedDict
from typing import Dict, List
import torch
import flwr as fl
import numpy as np
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from model2 import SmallCNN, train, test

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, trainloader, valloader, num_classes):
        super().__init__()
        self.trainloader = trainloader
        self.valloader = valloader
        self.model = SmallCNN(num_classes)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        logging.info(f"FlowerClient initialized with device {self.device}")

    def set_parameters(self, parameters: List[np.ndarray]):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)
        logging.info("Model parameters set")

    def get_parameters(self) -> List[np.ndarray]:
        logging.info("Getting model parameters")
        return [val.cpu().numpy() for val in self.model.state_dict().values()]

    def fit(self, parameters: List[np.ndarray], client_id: int):
        logging.info(f"Starting training for client {client_id}")
        self.set_parameters(parameters)

        # Simulate malicious behavior for specific clients
        malicious_client_ids = [0, 1, 2]
        if client_id in malicious_client_ids:
            logging.info(f"Client {client_id} performing gradient manipulation")
            for param in self.model.parameters():
                param.data += torch.randn_like(param) * 0.5

        # Training hyperparameters
        lr, momentum, epochs = 0.01, 0.9, 1
        logging.info(f"Training with lr={lr}, momentum={momentum}, epochs={epochs}")
        optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=momentum)
        train(self.model, self.trainloader, optimizer, epochs, self.device)

        logging.info("Training completed")
        return self.get_parameters()

    def evaluate(self, parameters: List[np.ndarray]):
        logging.info("Starting evaluation")
        self.set_parameters(parameters)
        loss, accuracy = test(self.model, self.valloader, self.device)
        logging.info(f"Evaluation completed with loss={loss}, accuracy={accuracy}")
        return loss, accuracy

def aggregate_weights(weights: List[np.ndarray], trim_ratio=0.4) -> List[np.ndarray]:
    """
    Aggregates weights using trimmed mean to mitigate the impact of outliers.
    """
    aggregated_weights = []
    for layer_weights in zip(*weights):
        stacked_weights = np.stack(layer_weights, axis=0)
        sorted_weights = np.sort(stacked_weights, axis=0)
        trim_count = int(len(stacked_weights) * trim_ratio)
        trimmed_weights = sorted_weights[trim_count:-trim_count]
        aggregated_weights.append(np.mean(trimmed_weights, axis=0))
    return aggregated_weights

def train_single_client(client_id: int, trainloader, valloader, global_parameters, num_classes):
    client = FlowerClient(trainloader, valloader, num_classes)
    return client_id, client.fit(global_parameters, client_id)

def collect_client_weights(trainloaders, valloaders, global_parameters, num_classes):
    """
    Collects weights from clients after training in parallel.
    """
    results = []
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(
                train_single_client, client_id, trainloader, valloader, global_parameters, num_classes
            )
            for client_id, (trainloader, valloader) in enumerate(zip(trainloaders, valloaders))
        ]
        results = [future.result() for future in futures]

    client_weights = [weights for _, weights in results]
    return client_weights

def train_grad(trainloaders, valloaders, num_classes):
    """
    Main function for training clients, aggregating weights, and updating the global model.
    """
    global_model = SmallCNN(num_classes)
    global_parameters = [val.cpu().numpy() for val in global_model.state_dict().values()]

    for iteration in range(5):
        logging.info(f"Starting iteration {iteration + 1}/5")

        # Collect client weights in parallel
        client_weights = collect_client_weights(trainloaders, valloaders, global_parameters, num_classes)

        # Aggregate weights using trimmed mean
        aggregated_parameters = aggregate_weights(client_weights)

        # Update global model
        global_model.load_state_dict(OrderedDict({
            k: torch.tensor(v) for k, v in zip(global_model.state_dict().keys(), aggregated_parameters)
        }), strict=True)

        # Evaluate global model
        global_client = FlowerClient(trainloaders[0], valloaders[0], num_classes)
        loss, accuracy = global_client.evaluate(aggregated_parameters)
        logging.info(f"Global model evaluation - Loss: {loss}, Accuracy: {accuracy}")

    logging.info("Training process completed")
