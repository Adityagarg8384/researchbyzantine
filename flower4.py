# pylint: disable=too-many-locals
# pylint: disable-all

"""
high level support for doing this and that.
"""

#Weighted aggregation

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
import copy
import math


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def flatten_params(state_dict, device=None):
    tensors = []
    for k, v in state_dict.items():
        t = v.detach().cpu().float().view(-1)
        tensors.append(t)
    return torch.cat(tensors)

# Helper: load flattened delta back into state_dict shape (not needed here if we work with state_dicts directly)
def param_norm_from_state_dict(state_dict):
    vec = flatten_params(state_dict)
    return torch.norm(vec).item()

# Helper: project delta (state_dict difference) to L2 ball of radius C
# --- REPLACEMENT: robust project_state_dict_delta (dtype & device safe) ---
def project_state_dict_delta(pre_state_dict, post_state_dict, C, device):
    # Ensure all tensors are float32 on CPU before flattening
    def to_flat_cpu(state):
        parts = []
        for k, v in state.items():
            tv = v.detach().cpu().float().view(-1)
            parts.append(tv)
        return torch.cat(parts)

    pre_vec = to_flat_cpu(pre_state_dict).to(device)
    post_vec = to_flat_cpu(post_state_dict).to(device)
    delta_vec = post_vec - pre_vec
    delta_norm = torch.norm(delta_vec).item()
    if delta_norm <= C or C <= 0:
        # return post_state_dict but ensure float dtype and on CPU (consistent)
        return {k: v.detach().cpu().float() for k, v in post_state_dict.items()}

    scale = C / (delta_norm + 1e-12)
    scaled_state = OrderedDict()
    it = 0
    for name, pre_param in pre_state_dict.items():
        p = pre_param.detach().cpu().float()
        numel = p.numel()
        delta_slice = delta_vec[it:it + numel].reshape(p.shape).cpu() * float(scale)
        scaled_param = (p + delta_slice).float()  # keep on CPU float32
        scaled_state[name] = scaled_param
        it += numel
    return scaled_state



class FlowerClient(fl.client.NumPyClient):
    def __init__(self, trainloader, valloader, num_classes) -> None:
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.trainloader = trainloader
        self.valloader = valloader

        self.model = SmallCNN(num_classes).to(self.device)


        logging.info(f"FlowerClient initialized with device {self.device}")

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.Tensor(v).to(self.device) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=False)
        logging.info("Model parameters set")

    def get_parameters(self, config: Dict[str, Scalar]):
        logging.info("Getting model parameters")
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]
    
    def fit(self, parameters, client_id, traindata):
        logging.info(f"Starting training for client {client_id}")
        self.set_parameters(parameters)

        # Hyperparams for benign training (same as your earlier)
        lr, momentum, epochs = 0.01, 0.9, 1

        # Save pre-training state for delta computation (CPU tensors)
        pre_state = {k: v.clone().detach().cpu() for k, v in self.model.state_dict().items()}

        # --- Step A: perform benign local training (so we have a baseline update norm) ---
        optim = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=momentum)
        train(self.model, self.trainloader, optim, epochs, self.device)

        # Compute benign post-state and (optionally) benign delta norm for targeted layers
        post_state_benign = {k: v.clone().detach().cpu() for k, v in self.model.state_dict().items()}

        # ===== Specify which layers to attack (match substrings from state_dict keys) =====
        target_layer_names = ['fc1', 'fc2']  # example: change to the layers you want
        def is_target_key(k):
            return any(name in k for name in target_layer_names)

        # compute benign delta *restricted to target keys* (so C is relative to those layers)
        benign_target_delta = {k: (post_state_benign[k] - pre_state[k]) if is_target_key(k) else torch.zeros_like(pre_state[k]) for k in pre_state}
        benign_delta_norm_target = param_norm_from_state_dict(benign_target_delta)
        logging.info(f"Benign target-layer update norm (approx): {benign_delta_norm_target:.6f}")

        # List of malicious client ids (adjust as required)
        malicious_client_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8]

        # If not malicious, return normal trained state
        if client_id not in malicious_client_ids:
            logging.info(f"Client {client_id} is benign")
            return self.model.state_dict()

        # --- Step B: malicious optimization-based poisoning on target layers only ---
        logging.info(f"Client {client_id} performing targeted optimization-based poisoning")

        # Attack hyperparams (tune these)
        T_att = 5              # number of gradient-ascent steps
        lr_att = 1e-3            # ascent learning rate
        clip_factor = 1     # allowed delta norm factor relative to benign (target layers)
        C = max(1e-8, clip_factor * benign_delta_norm_target)

        # Create a separate model copy to run attack steps on
        attack_model = copy.deepcopy(self.model).to(self.device)
        attack_model.train()

        # Freeze non-target params to avoid computing gradients for them
        target_params = []
        for name, p in attack_model.named_parameters():
            if is_target_key(name):
                p.requires_grad = True
                target_params.append(p)
            else:
                p.requires_grad = False

        # Optimizer for ascent: only for target params
        ascent_optim = torch.optim.SGD(target_params, lr=lr_att)

        # Perform T_att gradient-ascent steps (only target params get updated)
        for t in range(T_att):
            ascent_optim.zero_grad()
            total_loss = 0.0
            num_batches = 0
            for xb, yb in self.trainloader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                preds = attack_model(xb)
                loss = F.cross_entropy(preds, yb)
                (-loss).backward()   # ascend
                total_loss += loss.item()
                num_batches += 1
                # If you want one-batch ascent per step, uncomment break here
                # break
            ascent_optim.step()
            logging.info(f"Ascent step {t+1}/{T_att}, avg local loss (before ascent) = {total_loss / max(1, num_batches):.4f}")

        # Build state_dict for attack model (CPU tensors)
        post_state_attack = {k: v.clone().detach().cpu() for k, v in attack_model.state_dict().items()}

        # Mask post_state_attack so non-target keys have zero delta (i.e., equal to pre_state).
        # This ensures projection only acts on target-layer deltas.
        masked_post_state = {}
        for k in pre_state:
            if is_target_key(k):
                masked_post_state[k] = post_state_attack[k]
            else:
                masked_post_state[k] = pre_state[k].clone()  # no change for non-targets

        # Project the (target-only) attack delta so its L2 norm <= C
        projected_state = project_state_dict_delta(pre_state, masked_post_state, C, self.device)

        # Build final mapped state: use projected params for target keys, use benign-trained params for non-targets
        mapped = OrderedDict()
        for k in self.model.state_dict().keys():
            if is_target_key(k):
                mapped[k] = projected_state[k].to(self.device)
            else:
                # keep the benign-trained parameter (so attack affects only target layers)
                mapped[k] = post_state_benign[k].to(self.device)

        # Load back and return
        self.model.load_state_dict(mapped, strict=False)
        logging.info(f"Client {client_id} finished targeted attack; projected target-layer delta norm limit C={C:.6f}")
        return self.model.state_dict()


    # def fit(self, parameters, client_id, traindata):
    #     logging.info(f"Starting training for client {client_id}")
    #     self.set_parameters(parameters)

    #     # Handle malicious clients with gradient manipulations
    #     malicious_client_ids = [0,1,2,3,4,5,6,7,8]
    #     if client_id in malicious_client_ids:
    #         logging.info(f"Client {client_id} performing gradient manipulation")
    #         for param in self.model.state_dict().values():
    #             param.data += torch.randn_like(param) * 0.01
    #             # param.data= param.data*20

    #     # Set hyperparameters
    #     lr, momentum, epochs = 0.01, 0.9, 1
    #     logging.info(f"Training with lr={lr}, momentum={momentum}, epochs={epochs}")

    #     optim = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=momentum)
    #     train(self.model, self.trainloader, optim, 1, self.device)

    #     logging.info("Training completed")
    #     return self.model.state_dict()

    def evaluate(self, parameters: List[np.ndarray]):
        logging.info("Starting evaluation")
        loss, accuracy = test(self.model, self.valloader, self.device)
        logging.info(f"Evaluation completed with loss={loss}, accuracy={accuracy}")
        return loss, accuracy

def generate_probes(num_probes: int, input_shape: tuple) -> list:
    """
    Generates a list of synthetic random probes with the specified shape.

    Args:
        num_probes (int): The number of probes to generate.
        input_shape (tuple): The shape of a single probe (channels, height, width).

    Returns:
        A list of torch.Tensor objects, each representing a probe.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    probes_list = [
        torch.randn(1, *input_shape).to(device) for _ in range(num_probes)
    ]
    return probes_list

def predict_fingerprint(fingerprint_history: List[torch.Tensor]) -> torch.Tensor:
    """Average the last up to 5 fingerprints; if history empty return None."""
    if not fingerprint_history:
        return None
    num_for_prediction = min(5, len(fingerprint_history))
    recent = fingerprint_history[-num_for_prediction:]
    return torch.mean(torch.stack(recent, dim=0), dim=0)

# --- REPLACEMENT: robust generate_fingerprint (collects per-probe activations) ---
def generate_fingerprint(model: torch.nn.Module, probes: List[torch.Tensor], intermediate_layers_names: List[str]) -> torch.Tensor:
    """
    Collect activation summaries for given layer-name substrings across multiple probes.
    Returns a single 1-D fingerprint tensor (float32).
    """
    model.eval()
    activations = {name: [] for name in intermediate_layers_names}

    # create hooks that append activations across probes
    hooks = []
    def make_hook(key):
        def hook(module, input, output):
            # flatten across all non-batch dims; keep dtype float32
            with torch.no_grad():
                out = output.detach()
                # if batch dimension exists, average pool across batch
                if out.dim() > 1 and out.shape[0] > 1:
                    out = out.mean(dim=0)
                activations[key].append(out.view(-1).cpu().float())
        return hook

    # register hooks for modules whose name contains the substring
    registered = []
    for name, module in model.named_modules():
        for key in intermediate_layers_names:
            if key in name:
                hooks.append(module.register_forward_hook(make_hook(key)))
                registered.append(name)

    # if nothing matched, try matching top-level attribute names (fallback)
    if not hooks:
        for key in intermediate_layers_names:
            if hasattr(model, key):
                module = getattr(model, key)
                hooks.append(module.register_forward_hook(make_hook(key)))
                registered.append(key)

    # run probes
    device = next(model.parameters()).device if any(p is not None for p in model.parameters()) else torch.device("cpu")
    with torch.no_grad():
        for probe in probes:
            probe = probe.to(device)
            model(probe)

    # remove hooks
    for h in hooks:
        h.remove()

    # Build fingerprint by averaging each layer's stored vectors across probes, then concatenating layers
    finger_parts = []
    for key in intermediate_layers_names:
        arrs = activations.get(key, [])
        if not arrs:
            # push a small zero vector to keep shapes consistent if some layers missing
            continue
        stacked = torch.stack(arrs, dim=0)   # (num_probes, features)
        mean_vec = stacked.mean(dim=0)
        finger_parts.append(mean_vec)

    if not finger_parts:
        return torch.tensor([], dtype=torch.float32)

    fingerprint = torch.cat(finger_parts).float()
    return fingerprint


def compute_consistency_score(fingerprint_history: List[torch.Tensor], new_fingerprint: torch.Tensor) -> float:
    """
    Returns a finite non-negative score; lower -> more consistent (benign).
    If we cannot compute predicted fingerprint (history empty), return a finite
    fallback based on the norm of the fingerprint (so it's comparable across clients).
    """
    if new_fingerprint.nelement() == 0:
        return float('inf')  # still treat missing fingerprint as infinite
    pred = predict_fingerprint(fingerprint_history)
    if pred is None:
        # No history: use the L2 norm of new fingerprint scaled by dimension as fallback
        return float(torch.norm(new_fingerprint).pow(2).item())
    # ensure shapes match
    if pred.shape != new_fingerprint.shape:
        # try to align by truncation/padding (simple heuristic)
        min_len = min(pred.numel(), new_fingerprint.numel())
        return float(torch.norm(new_fingerprint.view(-1)[:min_len] - pred.view(-1)[:min_len]).pow(2).item())
    score = torch.norm(new_fingerprint - pred).pow(2).item()
    return float(score)

def collect_client_weights(trainloaders, valloaders, global_model_parameters, num_classes):
    """
    Collects the weights of each client after training.
    """
    client_id = 0
    clients = []
    weight=[]
    conv1_weight, conv1_bias, conv2_weight, conv2_bias = [], [], [], []
    fc1_weight, fc1_bias, fc2_weight, fc2_bias = [], [], [], []

    # Sequential processing instead of parallel
    for trainloader, valloader in zip(trainloaders, valloaders):
        client, weights = train_single_client(client_id, trainloader, valloader, global_model_parameters, num_classes)
        clients.append(client)
        conv1_weight.append(weights.get('conv1.weight'))
        conv1_bias.append(weights.get('conv1.bias'))
        conv2_weight.append(weights.get('conv2.weight'))
        conv2_bias.append(weights.get('conv2.bias'))
        fc1_weight.append(weights.get('fc1.weight'))
        fc1_bias.append(weights.get('fc1.bias'))
        fc2_weight.append(weights.get('fc2.weight'))
        fc2_bias.append(weights.get('fc2.bias'))
        weight.append(weights)
        client_id += 1

    return conv1_weight, conv1_bias, conv2_weight, conv2_bias, fc1_weight, fc1_bias, fc2_weight, fc2_bias, clients, weight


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
    # Initialize the global model and its parameters once at the start
    global_model = SmallCNN(num_classes)
    global_model_parameters = [val.cpu().numpy() for _, val in global_model.state_dict().items()]
    global_client = FlowerClient(trainloaders[0], valloaders[0], num_classes)
    
    # Fed-DNA specific initializations
    client_dna = {}
    intermediate_layers = ['fc1', 'fc2']
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Generate probes once
    sample_batch, _ = next(iter(trainloaders[0]))
    input_shape = sample_batch.shape[1:]
    probes = generate_probes(10, input_shape)

    e = []  # To store loss history
    ac = [] # To store accuracy history

    malicious_client_score=[]
    non_malicious_client_score1=[]
    non_malicious_client_score2=[]

    for iteration in range(40):
        logging.info(f"Starting iteration {iteration + 1}/40")
        
        scores = {}
        client_updates = []
        
        # Step 1: Train all clients and collect their scores and updates
        for client_id in range(len(trainloaders)):
            client = FlowerClient(trainloaders[client_id], valloaders[client_id], num_classes)
            client.set_parameters(global_model_parameters)
            
            updated_state_dict = client.fit(global_model_parameters, client_id, trainloaders[client_id])
            updated_params_list = [val.cpu().numpy() for _, val in updated_state_dict.items()]
            client_updates.append(updated_params_list)

            hypothetical_state_dict = OrderedDict({
                name: torch.from_numpy(param).to(device)
                for name, param in zip(client.model.state_dict().keys(), updated_params_list)
            })
            
            hypothetical_model = SmallCNN(num_classes).to(device)
            hypothetical_model.load_state_dict(hypothetical_state_dict, strict=False)
            
            new_fingerprint = generate_fingerprint(hypothetical_model, probes, intermediate_layers)
            dna_history = client_dna.get(client_id, [])
            score = compute_consistency_score(dna_history, new_fingerprint)
            scores[client_id] = score
            
            dna_history.append(new_fingerprint)
            client_dna[client_id] = dna_history
        malicious_client_score.append(scores[0])
        non_malicious_client_score1.append(scores[9])
        non_malicious_client_score2.append(scores[10])
        print("Scores:", scores)
        
        # Step 2: Dynamically calculate threshold
        scores_values = list(scores.values())
        if len(scores_values) > 1:
            sorted_scores = sorted(scores_values)
            median = sorted_scores[len(sorted_scores) // 2]
            deviations = [abs(score - median) for score in scores_values]
            mad = sorted(deviations)[len(deviations) // 2]
            threshold = median + 3.0 * mad
        else:
            threshold = 0.0 # No filtering if only one client
        
        print("Dynamic Threshold:", threshold)
        
        # Step 3: Filter clients
        filtered_client_updates = []
        filtered_scores = []
        
        for client_id, score in scores.items():
            if score < threshold:
                filtered_scores.append(score)
                filtered_client_updates.append(client_updates[client_id])
                logging.info(f"Client {client_id} is benign with score {score:.4f}")
            else:
                logging.info(f"Client {client_id} is malicious with score {score:.4f}. Excluding from aggregation.")
        
        # Step 4: Handle case where all clients are filtered out
        if not filtered_client_updates:
            logging.warning("All clients were filtered out. The global model is not updated this round.")
        else:
            # Step 5: Perform aggregation on the filtered clients only using Inverse Linear Normalization
            
            # Handle potential zero scores to avoid division by zero
            # Add a very small epsilon to any zero score
            epsilon = 1e-6
            inv_filtered_scores = [1.0 / (s + epsilon) for s in filtered_scores]
            total_inv = sum(inv_filtered_scores)
            
            weights_from_filtered_scores = [s / total_inv for s in inv_filtered_scores]
            
            aggregated_weights = [np.zeros_like(p) for p in global_model_parameters]

            print("Weights from filtered scores:", weights_from_filtered_scores)

            for i, client_param_list in enumerate(filtered_client_updates):
                weight_factor = weights_from_filtered_scores[i]
                for j, param_array in enumerate(client_param_list):
                    aggregated_weights[j] += weight_factor * param_array

            # Update the global model parameters for the next round
            global_model_parameters = aggregated_weights
        
        # Evaluate the NEW global model
        global_client.set_parameters(global_model_parameters)
        loss, accuracy = global_client.evaluate(global_model_parameters)
        e.append(loss)
        ac.append(accuracy)
        
        print(f"Iteration {iteration+1} - Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
        print(f"Loss history: {e}")
        print(f"Accuracy history: {ac}")
        print("Malicious client scores over iterations:", malicious_client_score)
        print("Non-malicious client 1 scores over iterations:", non_malicious_client_score1)
        print("Non-malicious client 2 scores over iterations:", non_malicious_client_score2)

# def train_grad(trainloaders, valloaders, num_classes):
#     """
#     Main function to train clients in parallel, compute aggregated weights, and update the global model.
#     """
#     global_model = SmallCNN(num_classes)
#     global_model2= SmallCNN(num_classes)
#     global_model_parameters = [val.cpu().numpy() for _, val in global_model.state_dict().items()]

#     intermediate_layers = ['conv1', 'conv2']

#     global_client = FlowerClient(trainloaders[0], valloaders[5], num_classes)

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # Define the shape for your SmallCNN model (channels, height, width)
#     # model_input_shape = (3, 28, 28)
#     model_input_shape = (3, 32, 32)

#     # Generate 10 synthetic probes

#     sample_batch, _ = next(iter(trainloaders[0]))
#     print(sample_batch.shape)  # e.g. torch.Size([batch, channels, H, W])

# # Use this shape for probes (excluding batch dimension)
#     input_shape = sample_batch.shape[1:]  # (C, H, W)
#     probes = generate_probes(10, input_shape)
#     # probes = generate_probes(10, model_input_shape)
#     scores = {}
#     client_dna = {}

#     print(f"Generated {len(probes)} probes.")
#     print(f"The shape of a single probe is: {probes[0].shape}")

#     prevparameters= global_model_parameters
#     i=0
#     threshold= 0.5

#     previouserror=float('inf')

#     prevstd=1
#     e=[]
#     ac=[]
#     print(torch.cuda.is_available())  # Should return True
#     print(torch.version.cuda)   

#     for iteration in range(40):
#         client_updates = []
#         logging.info(f"Starting iteration {iteration + 1}/2")
#         # parameters= get_parameters()
#         # conv1_weight, conv1_bias, conv2_weight, conv2_bias, fc1_weight, fc1_bias, fc2_weight, fc2_bias, clients, weight = collect_client_weights(
#         #     trainloaders, valloaders, global_model_parameters, num_classes
#         # )

#         # new_state_dict = {
#         #     "conv1.weight": conv1_weight,
#         #     "conv1.bias": conv1_bias,
#         #     "conv2.weight": conv2_weight,
#         #     "conv2.bias": conv2_bias,
#         #     "fc1.weight": fc1_weight,
#         #     "fc1.bias": fc1_bias,
#         #     "fc2.weight": fc2_weight,
#         #     "fc2.bias": fc2_bias,
#         # }

#         for i in range(num_classes):
#             print("Hello world")
#             hypothetical_model= SmallCNN(num_classes).to(device)
#             hypothetical_model.load_state_dict(weight[i], strict=False)
#             print("Hello world1")
#             new_fingerprint = generate_fingerprint(hypothetical_model, probes, intermediate_layers)
#             print("Hello world2")
#             dna_history = client_dna.get(i, [])
#             score = compute_consistency_score(dna_history, new_fingerprint)
#             scores[i] = score

#             dna_history.append(new_fingerprint)
#             client_dna[i] = dna_history

#             logging.info(f"Client {i} consistency score: {score}")

#         score_tensor = torch.tensor(list(scores.values()), dtype=torch.float32)
#         print(scores)
#         weights_from_scores = F.softmax(-score_tensor, dim=0).tolist()

#         aggregated_weights = [np.zeros_like(p) for p in global_model_parameters]
#         for i, client_param_list in enumerate(client_updates):
#             weight = weights_from_scores[i]
#             for j, param in enumerate(client_param_list):
#                 aggregated_weights[j] += weight * param

#         # n = len(conv1_weight)
#         # conv1_matrix, conv2_matrix, fc1_matrix, fc2_matrix, average, weight = compute_cosine_similarity(
#         #     n, conv1_weight, conv2_weight, fc1_weight, fc2_weight, global_model_parameters
#         # )

#         # print(average)
#         # newthreshold= threshold- (0.01)*i
#         # if newthreshold<=0:
#         #     logging.info("New threshold is less than zero")
#         #     break
#         # # Calculate thresholds
#         # threshold=newthreshold
#         # average = torch.tensor(average, dtype=torch.float32)
#         # std = torch.std(average)
#         # # torch.s
#         # average= torch.sort(average)
#         # average= average[::-1]
#         # threshold=threshold+0.04
#         # print(threshold)
#         # if(threshold>=0.8):
#         #     threshold= 0.8
       
#         # filtered_nodes = []
#         # previous_value = float('inf')
#         # for i in range(len(average)):
#         #     if average[i]>= threshold:
#         #         filtered_nodes.append((i,average[i]))
        
#         # if not filtered_nodes:
#         #     average_tensor = torch.tensor(average)
#         #     max_val, max_idx = torch.max(average_tensor, 0)  # Find the largest value and its index
#         #     filtered_nodes.append((max_idx.item(), max_val.item()))
#         #     logging.info("No value found above threshold; appending largest value instead.")

#         # values = [(i, val) for i, val in filtered_nodes]
#         # print(values)

#         # totalsum = sum(val for _, val in filtered_nodes)
#         # if totalsum==0:
#         #     logging.info("No new node found")
#         #     break
        
#         # if totalsum != 0:
#         #     values = [(i, val / totalsum) for i, val in values]

#         # newparameters = {name: torch.zeros_like(param) for name, param in clients[0].model.state_dict().items()}
#         # for client_id, weight_factor in values:
#         #     for name, param in clients[client_id].model.state_dict().items():
#         #         newparameters[name] += weight_factor * param.data
        
#         # global_model_parameters = [
#         #     param.cpu().numpy() if isinstance(param, torch.Tensor) else param
#         #     for _, param in newparameters.items()
#         # ]

#         # error = compute_error(global_model_parameters, prevparameters)
#         # logging.info(f"Error is: {error}")
#         global_model_parameters = aggregated_weights
#         prevparameters=global_model_parameters

#         global_client.set_parameters(global_model_parameters)
#         loss, accuracy=global_client.evaluate(global_model_parameters)
#         e.append(loss)
#         ac.append(accuracy)

#         print(e)
#         print(ac) this is the whole code, see in this 

