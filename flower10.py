# pylint: disable=too-many-locals
# pylint: disable-all

"""
High-level support for federated learning with Flower and PyTorch.
"""

#MultiKrum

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


def apply_multi_krum(client_weights, num_to_consider, m):
    """
    Apply the Multi-Krum algorithm to select the most reliable client updates.

    Args:
        client_weights (List[OrderedDict]): List of client weight dictionaries.
        num_to_consider (int): Number of neighbors to consider in the distance computation.
        m (int): Number of top updates to select for aggregation.

    Returns:
        List[OrderedDict]: The selected client weights after applying Multi-Krum.
    """
    num_clients = len(client_weights)
    distances = np.zeros((num_clients, num_clients))

    # Compute pairwise distances between client weights
    for i in range(num_clients):
        for j in range(num_clients):
            if i != j:
                distances[i][j] = sum(
                    torch.sum((client_weights[i][k] - client_weights[j][k]) ** 2).item()
                    for k in client_weights[i].keys()
                )

    # Compute Krum scores for each client
    krum_scores = []
    for i in range(num_clients):
        sorted_distances = np.sort(distances[i])[:num_to_consider]  # Consider only closest `num_to_consider` distances
        score = sum(sorted_distances)
        krum_scores.append(score)

    # Select the top `m` clients with the lowest Krum scores
    selected_indices = np.argsort(krum_scores)[:m]
    selected_weights = [client_weights[i] for i in selected_indices]

    return selected_weights, selected_indices



def compute_error(global_parameters: List[np.ndarray], true_parameters: List[np.ndarray]) -> float:
    """
    Compute the L2 norm (Euclidean distance) between global and true parameters.
    """
    errors = [
        torch.norm(torch.tensor(global_param) - torch.tensor(true_param)).pow(2).item()
        for global_param, true_param in zip(global_parameters, true_parameters)
    ]
    return sum(errors)

def aggragate_weight(client_weights, numconsider):
    """
    Aggregate the client weights by computing their mean.

    Args:
        client_weights (list): List of client weights, where each weight is a dictionary of model parameters.
        numconsider (int): Number of weights to consider for aggregation.

    Returns:
        dict: Aggregated model weights.
    """
    aggregated_weights = {}

    # Ensure all inputs are NumPy arrays
    for idx, client_weight in enumerate(client_weights):
        for key in client_weight:
            if not isinstance(client_weight[key], np.ndarray):
                client_weights[idx][key] = client_weight[key].cpu().numpy() if isinstance(client_weight[key], torch.Tensor) else np.array(client_weight[key])


    # Initialize aggregated weights with zeros
    for key in client_weights[0].keys():
        aggregated_weights[key] = np.zeros_like(client_weights[0][key])

    # Compute the mean of the weights across the selected clients
    for client_idx in range(numconsider):
        for key in client_weights[client_idx]:
            aggregated_weights[key] += client_weights[client_idx][key]  # Element-wise addition

    for key in aggregated_weights:
        aggregated_weights[key] /= numconsider  # Element-wise mean

    return aggregated_weights



def train_grad(trainloaders, valloaders, num_classes):
    """
    Main function to train clients sequentially, compute aggregated weights with Krum, 
    and update the global model.
    """
    logging.info("Executing Krum method")
    global_model = SmallCNN(num_classes)
    global_model_parameters = [val.cpu().numpy() for _, val in global_model.state_dict().items()]

    previousparameter=global_model_parameters

    global_client = FlowerClient(trainloaders[0], valloaders[0], num_classes)
    global_model_parameters2 = [val.cpu().numpy() for _, val in global_model.state_dict().items()]
    ac=[]
    lo=[]
    

    for iteration in range(40):
        logging.info(f"Starting iteration {iteration + 1}/15")

        # Collect client weights sequentially
        client_weights, clients = collect_client_weights(
            trainloaders, valloaders, global_model_parameters, num_classes, flag=0
        )


        # Apply Krum to select the best set of weights
        num_to_consider = len(client_weights) # Exclude two potential outliers
        selected_weights, selected_index = apply_multi_krum(client_weights, num_to_consider, 15)

        aggregated_weights = aggragate_weight(selected_weights, 15)

        # Update global model with selected weights

        # newparameters = {name: torch.zeros_like(param) for name, param in clients[0].model.state_dict().items()}
        # for name, param in clients[selected_index].model.state_dict().items():
        #     newparameters[name] += param.data

        # new_parameters= [
        #     param.cpu().numpy() if isinstance(param, torch.Tensor) else param
        #     for _, param in newparameters.items()
        # ]

        # true_newparameters = {name: torch.zeros_like(param) for name, param in clients[0].model.state_dict().items()}
        # for name, param in .items():
        #     newparameters[name] += param.data

        # true_new_parameters= [
        #     param.cpu().numpy() if isinstance(param, torch.Tensor) else param
        #     for _, param in true_newparameters.items()
        # ]

        # new_parameters = [param.cpu().numpy() for _, param in client_weights[selected_index].items()]
        # true_new_parameters = [param.cpu().numpy() for _, param in aggragate_weights.items()]
        # Compute the error between old and new global parameters

        new_parameters=[
            param.cpu().numpy() if isinstance(param, torch.Tensor) else param
            for _, param in aggregated_weights.items()
        ]
        

        # true_new_parameters= [
        #     param.cpu().numpy() if isinstance(param, torch.Tensor) else param
        #     for _, param in aggragate_weights.items()
        # ]
        
        error = compute_error(previousparameter, new_parameters)
        logging.info(f"Error is: {error}")

        # Update global_model_parameters for the next iteration
        previousparameter= new_parameters

        # Set updated weights in global client
        global_model_parameters=new_parameters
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
