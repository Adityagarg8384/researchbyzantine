# pylint: disable=too-many-locals
# pylint: disable-all

"""
high level support for doing this and that.
"""

from model2 import train, SmallCNN, test
import torch
import logging
from sklearn.metrics.pairwise import cosine_similarity

def train_grad(trainloaders, valloaders, numclasses):

    # gradient=[]
    malicious_client_ids=[0,1,2]
    modellist=[]
    
    j=0
    for i in trainloaders:
        
        model= SmallCNN(numclasses)
        # trainloader_forid= trainloaders[int(i)]
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        lr = 0.01
        momentum = 0.9
        epochs = 1

        if(j in malicious_client_ids):
            print("Applying attack " , j)
            for param in model.parameters():
                param.data *= 2 
            for param in model.parameters():
                param.data += torch.randn_like(param) * 10000

        optim = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    
        
        train(model,i, optim,epochs, device)
        modellist.append(model)

    for model in modellist:
        test(model,valloaders[0], )


        # # gradient.append(gradient_temp)
        # # avg_gradients = {name: torch.mean(torch.stack([batch[name] for batch in gradient_temp]), dim=0)
        # #                  for name in gradient_temp[0].keys()}
        # flat_gradient = torch.cat([g.flatten() for g in gradient_temp.values()])
        # print(flat_gradient)
        # gradient.append(flat_gradient)
        # j=j+1

    # for i in range(len(gradient)):
    #     for j in range(len(gradient)):
    #         similarity = cosine_similarity(gradient[i].unsqueeze(0), gradient[j].unsqueeze(0))
    #         logging.info(f"Cosine similarity between Client {i + 1} and Client {j + 1}: {similarity.item():.4f}")
    
    

