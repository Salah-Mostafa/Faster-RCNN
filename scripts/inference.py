import os 
import torch
from PIL import Image
from torchvision.transforms import functional as F
from data.datareader import train_valid_sets
from models.model_loader import faster_rcnn 
from configs.config import DEVICE

import matplotlib.pyplot as plt
import matplotlib.patches as patches



# calling the model and enable the evaluation mode..
model = faster_rcnn()

model.eval()

with torch.inference_mode():
    
    # reading the paths of four images for testing...
    root = r"C:\Users\Salah\Downloads\test_images"
    files = os.listdir(root)

    images = []
    for f in files:
        image_path = os.path.join(root, f)

        image = Image.open(image_path).convert("RGB")
        image = F.to_tensor(image)

        images.append(image)


    predictions = model([img.to(DEVICE) for img in images])
    
    train_subset, _ = train_valid_sets()

    rows, cols = 2, int(len(images)/2)
    fig, ax = plt.subplots(rows, cols, figsize=(17, 11))
    ax = ax.flatten()

    for i in range(rows * cols):

        # Convert image tensor to NumPy
        img = images[i].permute(1, 2, 0).cpu().numpy()

        boxes = predictions[i]["boxes"].cpu()
        labels = predictions[i]["labels"].cpu()
        scores = predictions[i]["scores"].cpu()

        ax[i].imshow(img)

        for box, label, score in zip(boxes, labels, scores):
            if score < 0.70:
                continue

            x1, y1, x2, y2 = box.tolist()

            width = x2 - x1
            height = y2 - y1
            rect = patches.Rectangle((x1, y1), width, height, linewidth=1, 
                                     edgecolor="red", facecolor="none")

            ax[i].add_patch(rect)
            class_name = train_subset.IDX_TO_CLASS[label.item()]
            ax[i].text(x1, y1, f"{class_name} {score:.2f}", color="white", backgroundcolor="red")
        
        ax[i].axis("off")   
            
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/test_predictions.png", dpi=300, bbox_inches="tight")
    plt.show()


