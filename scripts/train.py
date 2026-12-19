import torch
from configs.config import NUM_EPOCHS
from engine.trainer import train_epoch
from data.datamodule import dataLoaders

train_loader, _ = dataLoaders()
for epoch in range(NUM_EPOCHS):
    model, optimizer, avg_loss = train_epoch(train_loader)
    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Average Loss: {avg_loss:.4f}\n")
    
    torch.save({
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "avg_loss": avg_loss
    }, "models/faster_rcnn_model.pth")
    
    
    
    
    
    
# Results
    """
Epoch [1/10], Average Loss: 0.3890
Epoch [2/10], Average Loss: 0.2782
Epoch [3/10], Average Loss: 0.2465




Evaluation Results
-------------------------
mAP@0.50:      0.6895
mAP@0.75:      0.4363
mAP@0.50:0.95: 0.4108

Per-Class AP:
Class ID 01: AP = 0.4839
Class ID 02: AP = 0.4365
Class ID 03: AP = 0.3046
Class ID 04: AP = 0.3007
Class ID 05: AP = 0.3539
Class ID 06: AP = 0.5607
Class ID 07: AP = 0.5134
Class ID 08: AP = 0.5190
Class ID 09: AP = 0.2829
Class ID 10: AP = 0.3542
Class ID 11: AP = 0.3100
Class ID 12: AP = 0.4597
Class ID 13: AP = 0.4349
Class ID 14: AP = 0.4617
Class ID 15: AP = 0.5066
Class ID 16: AP = 0.2650
Class ID 17: AP = 0.4538
Class ID 18: AP = 0.3216
Class ID 19: AP = 0.4534
Class ID 20: AP = 0.4396
    """