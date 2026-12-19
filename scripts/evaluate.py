from configs.config import DEVICE
from data.datamodule import dataLoaders
from models.model_loader import faster_rcnn
from engine.evaluator import evaluate_epoch




def main():

    model = faster_rcnn()
    _, validation_loader = dataLoaders()
    results = evaluate_epoch(model, validation_loader, DEVICE)

    print("\nEvaluation Results")
    print("-------------------------")

    print(f"mAP@0.50:      {results['map_50']:.4f}")
    print(f"mAP@0.75:      {results['map_75']:.4f}")
    print(f"mAP@0.50:0.95: {results['map']:.4f}")

    print("\nPer-Class AP:")

    classes = results["classes"]
    class_aps = results["map_per_class"]

    for class_id, ap in zip(classes, class_aps):

        print(
            f"Class ID {class_id.item():02d}: "
            f"AP = {ap.item():.4f}"
        )


if __name__ == "__main__":
    main()
