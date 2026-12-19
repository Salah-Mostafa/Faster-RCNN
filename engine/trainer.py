import torch
from data.datamodule import dataLoaders
from configs.config import DEVICE
from models.faster_rcnn import model, optimizer


def train_epoch(train_loader):
    
    # Set the model to training mode (this is important for layers like dropout and batch normalization)
    model.train()

    running_loss = 0.0 
    total_batchs = len(train_loader)

    for images, targets in train_loader:
        
        images = [image.to(DEVICE) for image in images]
        targets = [
            {k:v.to(DEVICE) for k, v in t.items()}
            for t in targets
            ]

        # Assign the gradients to zero before backpropagation
        optimizer.zero_grad()
                
        loss_dict = model(images, targets)
        
        total_loss = sum(loss for loss in loss_dict.values())
        
        # for test...
        if not torch.isfinite(total_loss):
            print("Non-finite loss detected!")
            break
        
        # Perform backpropagation to compute/calculate gradients
        total_loss.backward()
        
        # Update the model parameters based on the computed gradients
        optimizer.step()
        
        running_loss += total_loss.item()  # Accumulate the loss for this batch
        
    avg_loss = running_loss / total_batchs
    return model, optimizer, avg_loss