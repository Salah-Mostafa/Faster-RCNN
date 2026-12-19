import torch
from engine.metrics import DetectionMetrics



def evaluate_epoch(model, val_loader, device):
    
    model.eval()
    with torch.no_grad():
        
        metrics = DetectionMetrics()
        
        for images, targets in val_loader:
            images = [img.to(device) for img in images]
            
            predictions = model(images)
            
        
            metrics.update(predictions, targets)
            
    results = metrics.compute()
    return results
