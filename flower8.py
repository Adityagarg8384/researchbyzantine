# pylint: disable=too-many-locals
# pylint: disable-all

"""
high level support for doing this and that.
"""
#FedAvg

import logging
from collections import OrderedDict
from typing import Dict, List
from flwr.common import Scalar  # Import Scalar from flwr.common
import torch
import flwr as fl
import numpy as np
import torch.nn.functional as F
import concurrent.futures
from model3 import SmallCNN, train, test


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class FlowerClient(fl.client.NumPyClient):
    def __init__(self, trainloader, valloader, num_classes) -> None:
        super().__init__()

        self.trainloader = trainloader
        self.valloader = valloader

        self.model = SmallCNN(num_classes)

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        logging.info(f"FlowerClient initialized with device {self.device}")

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.Tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)
        logging.info("Model parameters set")

    def get_parameters(self, config: Dict[str, Scalar]):
        logging.info("Getting model parameters")
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def fit(self, parameters, client_id, traindata):
        logging.info(f"Starting training for client {client_id}")
        self.set_parameters(parameters)

        # Handle malicious clients with gradient manipulations
        malicious_client_ids = [0, 1, 2,3,4,5,6,7,8]
        if client_id in malicious_client_ids:
            logging.info(f"Client {client_id} performing gradient manipulation")
            for param in self.model.state_dict().values():
                param.data += torch.randn_like(param) * 0.6
                # param.data= param.data*20

        # Set hyperparameters
        lr, momentum, epochs = 0.01, 0.9, 1
        logging.info(f"Training with lr={lr}, momentum={momentum}, epochs={epochs}")

        optim = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=momentum)
        train(self.model, self.trainloader, optim, 1, self.device)

        logging.info("Training completed")
        return self.model.state_dict()

    def evaluate(self, parameters: List[np.ndarray]):
        logging.info("Starting evaluation")
        loss, accuracy = test(self.model, self.valloader, self.device)
        logging.info(f"Evaluation completed with loss={loss}, accuracy={accuracy}")
        return loss, accuracy


def collect_client_weights(trainloaders, valloaders, global_model_parameters, num_classes):
    """
    Collects the weights of each client after training.
    """
    client_id = 0
    clients = []
    conv1_weight, conv1_bias, conv2_weight, conv2_bias = [], [], [], []
    fc1_weight, fc1_bias, fc2_weight, fc2_bias = [], [], [], []

    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = []
        for trainloader, valloader in zip(trainloaders, valloaders):
            futures.append(executor.submit(train_single_client, client_id, trainloader, valloader, global_model_parameters, num_classes))
            client_id += 1

        results = [future.result() for future in concurrent.futures.as_completed(futures)]

    # Extract weights and clients from the results
    for client, weights in results:
        clients.append(client)
        conv1_weight.append(weights.get('conv1.weight'))
        conv1_bias.append(weights.get('conv1.bias'))
        conv2_weight.append(weights.get('conv2.weight'))
        conv2_bias.append(weights.get('conv2.bias'))
        fc1_weight.append(weights.get('fc1.weight'))
        fc1_bias.append(weights.get('fc1.bias'))
        fc2_weight.append(weights.get('fc2.weight'))
        fc2_bias.append(weights.get('fc2.bias'))

    return conv1_weight, conv1_bias, conv2_weight, conv2_bias, fc1_weight, fc1_bias, fc2_weight, fc2_bias, clients


def train_single_client(client_id, trainloader, valloader, global_model_parameters, num_classes):
    """
    Train a single client and return the trained model weights.
    """
    client = FlowerClient(trainloader, valloader, num_classes)
    client.set_parameters(global_model_parameters)

    # Train the client and return the model weights
    weights = client.fit(global_model_parameters, client_id, trainloader)
    return client, weights


def compute_cosine_similarity(n, conv1_weight, conv2_weight, fc1_weight, fc2_weight, global_model_parameters):
    """
    Compute cosine similarity matrices and average importance across clients.
    """
    global_model_tensor = torch.cat([torch.flatten(torch.tensor(p)) for p in global_model_parameters])

    conv1_matrix, conv2_matrix, fc1_matrix, fc2_matrix = [0.0 for _ in range(n)], [0.0 for _ in range(n)], [0.0 for _ in range(n)], [0.0 for _ in range(n)]
    average, sumarray = [0.0 for _ in range(n)], [0.0 for _ in range(n)]
    totalsum = 0

    device = conv1_weight[0].device

    for i in range(n):
        cosine_similarity1 = F.cosine_similarity(conv1_weight[i].view(-1).to(device), torch.tensor(global_model_parameters[0]).view(-1).to(device), dim=0)
        cosine_similarity2 = F.cosine_similarity(conv2_weight[i].view(-1).to(device), torch.tensor(global_model_parameters[2]).view(-1).to(device), dim=0)
        cosine_similarity_fc1 = F.cosine_similarity(fc1_weight[i].view(-1).to(device), torch.tensor(global_model_parameters[4]).view(-1).to(device), dim=0)
        cosine_similarity_fc2 = F.cosine_similarity(fc2_weight[i].view(-1).to(device), torch.tensor(global_model_parameters[6]).view(-1).to(device), dim=0)

        conv1_matrix[i], conv2_matrix[i], fc1_matrix[i], fc2_matrix[i] = cosine_similarity1, cosine_similarity2, cosine_similarity_fc1, cosine_similarity_fc2
        average[i] = (cosine_similarity1 + cosine_similarity2 + cosine_similarity_fc1 + cosine_similarity_fc2).item() / 4
        totalsum += average[i]

    for i in range(n):
        sumarray[i] = average[i] / totalsum

    return conv1_matrix, conv2_matrix, fc1_matrix, fc2_matrix, average

def compute_error(global_parameters: List[np.ndarray], true_parameters: List[np.ndarray]) -> float:
    """
    Compute the L2 norm (Euclidean distance) between global and true parameters.
    """
    errors = [
        torch.norm(torch.tensor(global_param) - torch.tensor(true_param)).pow(2).item()
        for global_param, true_param in zip(global_parameters, true_parameters)
    ]
    return sum(errors)

def train_grad(trainloaders, valloaders, num_classes):
    """
    Main function to train clients in parallel, compute aggregated weights, and update the global model.
    """
    global_model = SmallCNN(num_classes)
    global_model2= SmallCNN(num_classes)
    global_model_parameters = [val.cpu().numpy() for _, val in global_model.state_dict().items()]

    global_client = FlowerClient(trainloaders[0], valloaders[5], num_classes)

    prevparameters= global_model_parameters
    i=0
    threshold= 0

    previouserror=float('inf')

    prevstd=1
    e=[]
    ac=[]

    for iteration in range(40):
        logging.info(f"Starting iteration {iteration + 1}/2")

        # Collect client weights in parallel
        conv1_weight, conv1_bias, conv2_weight, conv2_bias, fc1_weight, fc1_bias, fc2_weight, fc2_bias, clients = collect_client_weights(
            trainloaders, valloaders, global_model_parameters, num_classes
        )

        # Compute cosine similarity
        n = len(conv1_weight)
        conv1_matrix, conv2_matrix, fc1_matrix, fc2_matrix, average = compute_cosine_similarity(
            n, conv1_weight, conv2_weight, fc1_weight, fc2_weight, global_model_parameters
        )

        print(average)
        # newthreshold= threshold- (0.01)*i
        # if newthreshold<=0:
        #     logging.info("New threshold is less than zero")
        #     break
        # # Calculate thresholds
        # threshold=newthreshold
        # average = torch.tensor(average, dtype=torch.float32)
        # std = torch.std(average)
        # # torch.s
        # average= torch.sort(average)
        # average= average[::-1]
        # threshold=threshold+0.02
        print(threshold)
        # if(threshold>=0.8):
        #     threshold= 0.8
       
        filtered_nodes = []
        previous_value = float('inf')
        for i in range(len(average)):
            if average[i]>= threshold:
                filtered_nodes.append((i,average[i]))
        
        if not filtered_nodes:
            average_tensor = torch.tensor(average)
            max_val, max_idx = torch.max(average_tensor, 0)  # Find the largest value and its index
            filtered_nodes.append((max_idx.item(), max_val.item()))
            logging.info("No value found above threshold; appending largest value instead.")

        values = [(i, val) for i, val in filtered_nodes]
        print(values)

        totalsum = sum(val for _, val in filtered_nodes)
        if totalsum==0:
            logging.info("No new node found")
            break
        
        if totalsum != 0:
            values = [(i, val / totalsum) for i, val in values]
        
        n= len(values)
        newparameters = {name: torch.zeros_like(param) for name, param in clients[0].model.state_dict().items()}
        for client_id, weight_factor in values:
            for name, param in clients[client_id].model.state_dict().items():
                newparameters[name] += ((1) *param.data)/(n)
        
        global_model_parameters = [
            param.cpu().numpy() if isinstance(param, torch.Tensor) else param
            for _, param in newparameters.items()
        ]

        error = compute_error(global_model_parameters, prevparameters)
        logging.info(f"Error is: {error}")
        prevparameters=global_model_parameters

        global_client.set_parameters(global_model_parameters)
        loss, accuracy=global_client.evaluate(global_model_parameters)
        e.append(loss)
        ac.append(accuracy)

        print(e)
        print(ac)