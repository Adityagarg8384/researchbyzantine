# pylint: disable=too-many-locals
# pylint: disable-all

"""
high level support for doing this and that.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Define two simple models
class SimpleModel(nn.Module):
    def _init_(self):
        super(SimpleModel, self)._init_()
        self.fc1 = nn.Linear(10, 5)  # Input: 10 -> Output: 5
        self.fc2 = nn.Linear(5, 1)   # Input: 5 -> Output: 1

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x

# Instantiate two models
model1 = SimpleModel()
model2 = SimpleModel()

# Initialize model2 weights to be slightly different (for demonstration)
with torch.no_grad():
    model2.fc1.weight += 0.01  # Slight modification
    model2.fc2.bias += 0.005  # Slight modification

# 1. Cosine Similarity
def cosine_similarity_weights(model1, model2):
    model1_weights = []
    model2_weights = []
    
    # Iterate through the layers and collect weight tensors
    for param1, param2 in zip(model1.parameters(), model2.parameters()):
        model1_weights.append(param1.view(-1).cpu().detach().numpy())
        model2_weights.append(param2.view(-1).cpu().detach().numpy())
    
    # Flatten the weight vectors and calculate cosine similarity
    model1_weights = np.concatenate(model1_weights)
    model2_weights = np.concatenate(model2_weights)
    
    cosine_sim = cosine_similarity([model1_weights], [model2_weights])
    return cosine_sim[0][0]


cosine_similarity()