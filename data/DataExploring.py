from data.datareader import train_valid_sets
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

#=========================== Exploration ========================            
train_dataset, valid_dataset = train_valid_sets()

print("Train:", len(train_dataset))
print("Validation:", len(valid_dataset))

image, target = train_dataset[0]

print("Image:", image.shape, image.dtype)
print("Boxes:", target["boxes"].shape, target["boxes"].dtype)
print("Labels:", target["labels"].shape, target["labels"].dtype)

print("Boxes:", target["boxes"])
print("Labels:", target["labels"])            
            
            
#=========================== Visualization =======================

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

idxs = np.random.choice(len(train_dataset), size=6, replace=False)
for i, idx in enumerate(idxs):
    image, target = train_dataset[idx]
    axes[i].imshow(image.permute(1, 2, 0))

    for box, label in zip(target["boxes"], target["labels"]):
        x1, y1, x2, y2 = box.tolist()

        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2,
            edgecolor="red",
            facecolor="none"
        )

        axes[i].add_patch(rect)
        class_name = train_dataset.IDX_TO_CLASS[label.item()]
        axes[i].text(x1, y1, class_name, color="white", backgroundcolor="red")

    axes[i].axis("off")
    axes[i].set_title(f"Image ID: {idx}")


fig.suptitle("Random Images with Ground Truth Annotations", fontsize=16)
plt.tight_layout()
plt.show()