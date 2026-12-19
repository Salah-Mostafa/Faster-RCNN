import os, numpy as np
import torch
from torchvision.transforms import functional as F
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
import xml.etree.ElementTree as ET
from configs.config import DATASET_ROOT


# Dataset module: PyTorch Dataset interface
class VOCDataset(Dataset):
    def __init__(self, root=None, split="train"):
        self.root=Path(root)
        self.split=split
        self.imgs=[]
        self.boxes=[]
        self.labels=[]
        
        self.VOC_CLASSES = [
            'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
            'bus', 'car', 'cat', 'chair', 'cow',
            'diningtable', 'dog', 'horse', 'motorbike', 'person',
            'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
        ]
        
        self.CLASS_TO_IDX = {
            name: idx + 1
            for idx, name in enumerate(self.VOC_CLASSES)
        }
        
        self.IDX_TO_CLASS = {
            idx: name
            for name, idx in self.CLASS_TO_IDX.items()
        }
        
        self._load_data()
        
    def _load_data(self):
        img_dir = self.root / 'JPEGImages'
        ann_dir = self.root / 'Annotations'
        split_file = self.root / 'ImageSets' / 'Main' / f'{self.split}.txt'
        
        with open(split_file) as f:
            img_ids = [id.strip() for id in f.readlines()]
            
        for img_id in img_ids:
            img_path = img_dir / f'{img_id}.jpg'
            ann_path = ann_dir / f'{img_id}.xml'
            
            if not img_path.exists() or not ann_path.exists():
                            continue
            
            self.imgs.append(img_path)

            # Load annotations
            tree = ET.parse(ann_path)
            root = tree.getroot()
            boxes = []
            labels = []
            for obj in root.findall('object'):
                label = obj.find('name').text
                bndbox = obj.find('bndbox')
                box = [
                    int(bndbox.find('xmin').text) - 1,
                    int(bndbox.find('ymin').text) - 1,
                    int(bndbox.find('xmax').text),
                    int(bndbox.find('ymax').text)
                ]
                boxes.append(box)
                labels.append(self.CLASS_TO_IDX[label])

            self.boxes.append(boxes)
            self.labels.append(labels)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        # Load image
        image = Image.open(self.imgs[idx]).convert("RGB")
        image = F.to_tensor(image)

        # Convert annotations to tensors
        boxes = torch.as_tensor(
            self.boxes[idx], dtype=torch.float32
        ).reshape(-1, 4)

        labels = torch.as_tensor(
            self.labels[idx], dtype=torch.int64
        )

        target = {
            "boxes": boxes,
            "labels": labels,
        }

        return image, target
                
                
                
#=========================== Collect Function ========================
root = DATASET_ROOT

def train_valid_sets():
    train_obj = VOCDataset(root=root, split='train')
    valid_obj = VOCDataset(root=root, split='val')  
    return train_obj, valid_obj