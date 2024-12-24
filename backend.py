# pylint: disable=too-many-locals
# pylint: disable-all

"""
high level support for doing this and that.
"""
import logging
import pickle
from pathlib import Path
from flask import Flask, jsonify, request
import flwr as fl
from flower import generate_client_fn
from server import get_on_fit_config, get_evaluate_fn
from datasets import preparedatasets
from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.utils import instantiate
from hydra.core.hydra_config import HydraConfig
import re
import numpy as np
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

# Import Krum strategy from Flower
from flwr.server.strategy import Krum

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

history = None
save_path = None

@hydra.main(config_path="conf", config_name="base", version_base=None)
def hydra_main(cfg: DictConfig):
    # global app
    app.config['HYDRA_CFG'] = cfg
    # app.run(debug=True, port=5000)

def start_simulation():
    print("Currently in the start_simulation congrats")
    global history, save_path
    cfg = app.config['HYDRA_CFG']

    # Removed the check for POST method since it's not required anymore
    data = {}  # Since we don't have an API call, no incoming data
    print("Hello world")
    print(data)
    train = []
    trainloaders, validationloaders, testloader = preparedatasets(50, 10)

    client_fn = generate_client_fn(trainloaders, validationloaders, 10)
    print("Client generated successfully")
    print("Generating Strategy")

    # Replace FedAvg with Krum strategy for Byzantine attack tolerance
    strategy = Krum( 
        fraction_fit=0.2,  # Fraction of clients participating in training
        min_fit_clients=10,  # Minimum number of clients required for training
        fraction_evaluate=0.2,  # Fraction of clients participating in evaluation
        min_evaluate_clients=10,  # Minimum number of clients required for evaluation
        min_available_clients=50,  # Minimum number of available clients
        on_fit_config_fn=get_on_fit_config({
            "lr": 0.01,
            "momentum": 0.9,
            "local_epochs": 1
        }),
        evaluate_fn=get_evaluate_fn(10, testloader),  # Evaluation function
    )

    print("Strategy generated successfully")
    print("Starting simulation")
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=50,
        config=fl.server.ServerConfig(num_rounds=8),
        strategy=strategy,
        client_resources={'num_cpus': 2}
    )

    print("Simulation started successfully")
    # return jsonify({"succ": "Successfully done the operation"})

def get_history():
    global history

    if history:
        return jsonify(history)
    else:
        return jsonify({"message": "History not available"})

if __name__ == "__main__":
    hydra_main()
    # Port= 5000
    # print("Backend is running ${Port}" )
    # app.run(debug=True, port= Port)
    start_simulation()  # Directly call start_simulation() make changes to apply krum in this
