# pylint: disable=too-many-locals
# pylint: disable-all

"""
High-level support for federated learning with Flower and PyTorch.
"""
#Trimmed Mean

import logging
from collections import OrderedDict
from typing import Dict, List
from flwr.common import Scalar
import torch
import numpy as np
from model3 import SmallCNN, train, test  # Assuming SmallCNN, train, and test are defined in model2.py

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class FlowerClient:
    def __init__(self, trainloader, valloader, num_classes) -> None:
        self.trainloader = trainloader
        self.valloader = valloader
        self.model = SmallCNN(num_classes)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        logging.info(f"FlowerClient initialized with device {self.device}")

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.Tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)
        logging.info("Model parameters set")

    def get_parameters(self):
        logging.info("Getting model parameters")
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def fit(self, parameters, client_id, trainloader, flag):
        logging.info(f"Starting training for client {client_id}")
        self.set_parameters(parameters)

        # Handle malicious clients with gradient manipulations
        malicious_client_ids = [0,1,2,3,4,5,6,7,8]
        if client_id in malicious_client_ids and flag == 0:
            logging.info(f"Client {client_id} performing gradient manipulation")
            for param in self.model.state_dict().values():
                param.data += torch.randn_like(param) * 0.6

        # Set hyperparameters
        lr, momentum, epochs = 0.01, 0.9, 1
        logging.info(f"Training with lr={lr}, momentum={momentum}, epochs={epochs}")

        optim = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=momentum)
        train(self.model, self.trainloader, optim, epochs, self.device)

        logging.info("Training completed")
        return self.model.state_dict()

    def evaluate(self, parameters: List[np.ndarray]):
        logging.info("Starting evaluation")
        self.set_parameters(parameters)
        loss, accuracy = test(self.model, self.valloader, self.device)
        logging.info(f"Evaluation completed with loss={loss}, accuracy={accuracy}")
        return loss, accuracy


def collect_client_weights(trainloaders, valloaders, global_model_parameters, num_classes, flag):
    """
    Collects the weights of each client after training sequentially.
    """
    clients = []
    client_weights = []

    for client_id, (trainloader, valloader) in enumerate(zip(trainloaders, valloaders)):
        logging.info(f"Training client {client_id}")
        client = FlowerClient(trainloader, valloader, num_classes)
        client.set_parameters(global_model_parameters)

        # Train the client and collect updated weights
        weights = client.fit(global_model_parameters, client_id, trainloader, flag)
        clients.append(client)
        client_weights.append(weights)

    return client_weights, clients


def apply_krum(client_weights, num_to_consider):
    """
    Apply the Krum algorithm to select the most reliable client update.

    Args:
        client_weights (List[OrderedDict]): List of client weight dictionaries.
        num_to_consider (int): Number of neighbors to consider in the distance computation.

    Returns:
        OrderedDict: The selected client weights after applying Krum.
    """
    num_clients = len(client_weights)
    distances = np.zeros((num_clients, num_clients))

    # Compute pairwise distances
    for i in range(num_clients):
        for j in range(num_clients):
            if i != j:
                distances[i][j] = sum(
                    torch.sum((client_weights[i][k] - client_weights[j][k]) ** 2).item()
                    for k in client_weights[i].keys()
                )

    # Compute Krum scores
    krum_scores = []
    for i in range(num_clients):
        sorted_distances = np.sort(distances[i])
        score = sum(sorted_distances[:num_to_consider])
        krum_scores.append(score)

    # Select the client with the minimum Krum score
    selected_index = np.argmin(krum_scores)
    return client_weights[selected_index], selected_index


def compute_error(global_parameters: List[np.ndarray], true_parameters: List[np.ndarray]) -> float:
    """
    Compute the L2 norm (Euclidean distance) between global and true parameters.
    """
    errors = [
        torch.norm(torch.tensor(global_param) - torch.tensor(true_param)).pow(2).item()
        for global_param, true_param in zip(global_parameters, true_parameters)
    ]
    return sum(errors)

def apply_trimmed_mean(client_weights, num_to_trim, global_model_parameters):
    # Calculate the distance (error) of each client's weights from the global model
    distances = np.zeros(len(client_weights))
    for i, client_weight in enumerate(client_weights):
        # Ensure client_weight is a dictionary
        if isinstance(client_weight, list):
            client_weight = {key: torch.Tensor(val) for key, val in client_weight.items()}

        # Calculate the L2 norm (Euclidean distance) between the current client's weights and the global model weights
        distance = sum(
            torch.sum((client_weight[key] - torch.Tensor(global_model_parameters[key])) ** 2).item()
            for key in client_weight.keys()
        )
        distances[i] = distance
    
    # Sort the clients by their distances (this will sort them by how far they are from the global model)
    sorted_indices = np.argsort(distances)
    trimmed_indices = sorted_indices[num_to_trim:len(sorted_indices) - num_to_trim]
    remaining_client_weights = [client_weights[i] for i in trimmed_indices]

    # Aggregate the remaining client weights by averaging
    aggregated_weights = {}
    for key in remaining_client_weights[0].keys():
        aggregated_weights[key] = np.mean([client_weight[key] for client_weight in remaining_client_weights], axis=0)

    return aggregated_weights

def apply_trimmed_mean(client_weights, num_to_trim, global_model_parameters):
    
    # Calculate the distance (error) of each client's weights from the global model
    distances = np.zeros(len(client_weights))

    device = next(iter(client_weights[0].values())).device

    for i, client_weight in enumerate(client_weights):
        # Calculate the L2 norm (Euclidean distance) between the current client's weights and the global model weights
        logging.info(f"The type of client weight is {type(client_weight)}")
        distance = sum(
            torch.sum((client_weight[key].to(device) - torch.Tensor(global_model_parameters[key]).to(device)) ** 2).item()
            for key in client_weight.keys()
        )
        distances[i] = distance
    
    # Sort the clients by their distances (this will sort them by how far they are from the global model)
    sorted_indices = np.argsort(distances)
    remaining_client_weights = [client_weights[i] for i in sorted_indices[num_to_trim:-num_to_trim]]

    # Aggregate the remaining client weights by averaging
    aggregated_weights = {}
    for key in remaining_client_weights[0].keys():
        aggregated_weights[key] = np.mean([client_weight[key].cpu() for client_weight in remaining_client_weights], axis=0)

    return aggregated_weights



def train_grad(trainloaders, valloaders, num_classes):
    """
    Main function to train clients sequentially, compute aggregated weights with Trimmed Mean,
    and update the global model.
    """
    logging.info("Executing Trimmed Mean method")
    global_model = SmallCNN(num_classes)
    global_model_parameters = [val.cpu().numpy() for _, val in global_model.state_dict().items()]

    previousparameter = global_model_parameters

    global_client = FlowerClient(trainloaders[0], valloaders[0], num_classes)
    global_model_parameters2 = [val.cpu().numpy() for _, val in global_model.state_dict().items()]
    ac = []
    lo = []

    for iteration in range(40):
        logging.info(f"Starting iteration {iteration + 1}/40")

        # Collect client weights sequentially
        client_weights, clients = collect_client_weights(
            trainloaders, valloaders, global_model_parameters, num_classes, flag=0
        )

        # Apply Trimmed Mean to select the best set of weights
        num_to_trim = len(client_weights) // 3  # For example, trim the top 25% and bottom 25% clients
        global_model_parameters = {k: v.cpu().numpy() for k, v in global_model.state_dict().items()}
        aggregated_weights = apply_trimmed_mean(client_weights, num_to_trim, global_model_parameters)

        # Convert the aggregated weights to numpy arrays
        new_parameters = [
            param.cpu().numpy() if isinstance(param, torch.Tensor) else param
            for _, param in aggregated_weights.items()
        ]
        
        # Compute the error between old and new global parameters
        error = compute_error(previousparameter, new_parameters)
        logging.info(f"Error is: {error}")

        # Update global_model_parameters for the next iteration
        previousparameter = new_parameters

        # Set updated weights in global client
        global_model_parameters = new_parameters
        global_client.set_parameters(new_parameters)

        # Evaluate the updated global model
        loss, accuracy = global_client.evaluate(new_parameters)
        ac.append(accuracy)
        lo.append(loss)

        logging.info(f"Iteration {iteration + 1} completed with loss={loss}, accuracy={accuracy}")
        print(lo)
        print(ac)
    
    print(ac)
    print(lo)
