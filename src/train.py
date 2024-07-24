import torch
import torch.nn as nn
import torch.optim as optim
import h5py
import yaml
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from src.model import PatchCNN

def main(config_path):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    # Load patches from HDF5 (simulate dataset)
    with h5py.File("data/patches.h5", "r") as f:
        X = torch.tensor(f["patches"][:]).permute(0,3,1,2).float() / 255.0
        y = torch.randint(0, 2, (X.size(0),))  # fake labels

    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)

    model = PatchCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"])

    for epoch in range(cfg["epochs"]):
        model.train()
        running_loss = 0.0
        for images, labels in tqdm(dataloader, desc=f"Epoch {epoch+1}"):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {running_loss/len(dataloader):.4f}")

    torch.save(model.state_dict(), "patch_cnn.pth")
    print("Training complete. Model saved.")

if __name__ == "__main__":
    main("experiments/config.yaml")