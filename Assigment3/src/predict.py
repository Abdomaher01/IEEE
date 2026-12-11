"""Predict benign/malignant probabilities for one 28x28x28 volume."""
import argparse
import json
import numpy as np
import torch
from model import NoduleCNN3D
from preprocessing import prepare_volumes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume", help="Path to .npy volume with shape (28,28,28) or (28,28,28,1)")
    args = parser.parse_args()
    volume = np.load(args.volume)
    if volume.ndim == 3: volume = volume[..., None]
    config = json.load(open("../../data/Assigment3/models/inference_config.json", encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NoduleCNN3D().to(device)
    state = torch.load("../../data/Assigment3/models/best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"]); model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(prepare_volumes(volume).to(device))).item()
    predicted = int(p >= config["threshold"])
    print(json.dumps({"predicted_class": config["class_names"][str(predicted)],
                      "threshold": config["threshold"],
                      "probabilities": {"benign": 1-p, "malignant": p},
                      "notice": "Educational model only; not clinically validated."}, indent=2))


if __name__ == "__main__": main()
