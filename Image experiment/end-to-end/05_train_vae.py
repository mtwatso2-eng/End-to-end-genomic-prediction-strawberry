"""
Step 5 (image experiment): train one VAE per random seed, following the template
the original VAE notebook (architecture, loss, and optimizer settings).

Run order: 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08
Input:  Image experiment/fullImages.pt
        Shared/keys/{seed}_trainKey.csv, Shared/keys/{seed}_testKey.csv
Output: end-to-end/vae_checkpoints/{seed}_vae_16.pth, seeds 1-50

Set SEEDS / NUM_EPOCHS below to run a subset. The template uses 1000 epochs for the full set.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.autograd import Variable
from torch.utils.data import DataLoader, TensorDataset

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(EXPERIMENT_DIR))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(EXPERIMENT_DIR)), "Shared"))
from data_utils import load_keys  # noqa: E402  (shared keys in Shared/)
from image_utils import require_images  # noqa: E402  (image paths in Image experiment/)
CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, "vae_checkpoints")

SEEDS = range(1, 51)
NUM_EPOCHS = 1000  # template: 1000 for full set
CHECKPOINT_EVERY = 100
BATCH_SIZE = 2**10
ENCODING_SIZE = 16
LEARNING_RATE = 1e-5  # template: 1e-3, then 1e-5, then 1e-7, then 1e-9

IMAGE_SIZE = (100, 100, 3)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()
        self.fc1 = nn.Linear(np.prod(IMAGE_SIZE), 400)
        self.fc21 = nn.Linear(400, ENCODING_SIZE)
        self.fc22 = nn.Linear(400, ENCODING_SIZE)
        self.fc3 = nn.Linear(ENCODING_SIZE, 400)
        self.fc4 = nn.Linear(400, np.prod(IMAGE_SIZE))

    def encode(self, x):
        h1 = F.relu(self.fc1(x))
        return self.fc21(h1), self.fc22(h1)

    def reparametrize(self, mu, logvar):
        std = logvar.mul(0.5).exp_()
        eps = torch.randn_like(std)
        return eps.mul(std).add_(mu)

    def decode(self, z):
        h3 = F.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(h3))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparametrize(mu, logvar)
        return self.decode(z), mu, logvar


reconstruction_function = nn.MSELoss(reduction="sum")


def loss_function(recon_x, x, mu, logvar):
    """Reconstruction loss plus KL divergence, as in the template."""
    bce = reconstruction_function(recon_x, x)
    # KL divergence: 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kld_element = mu.pow(2).add_(logvar.exp()).mul_(-1).add_(1).add_(logvar)
    kld = torch.sum(kld_element).mul_(-0.5)
    return bce + kld


def train_one_seed(seed, images):
    train_mask, test_mask, _ = load_keys(seed)
    train_images = images[train_mask]
    test_images = images[test_mask]

    train_loader = DataLoader(TensorDataset(train_images), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(test_images), batch_size=BATCH_SIZE, shuffle=True)

    model = VAE().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=LEARNING_RATE)
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{seed}_vae_{ENCODING_SIZE}.pth")

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0.0
        for (batch,) in train_loader:
            batch = batch.view(batch.size(0), -1).to(DEVICE)
            optimizer.zero_grad()
            recon_batch, mu, logvar = model(batch)
            loss = loss_function(recon_batch, batch, mu, logvar)
            loss.backward()
            epoch_loss += loss.item()
            optimizer.step()

        if epoch % CHECKPOINT_EVERY == 0 or epoch == NUM_EPOCHS - 1:
            torch.save(model.state_dict(), checkpoint_path)
            print(f"seed {seed} epoch {epoch}: train loss per image "
                  f"{epoch_loss / len(train_images):.3f}")

    # Test-set reconstruction error, averaged over pixels
    model.eval()
    with torch.no_grad():
        test_batch = test_images.view(test_images.size(0), -1).to(DEVICE)
        recon, _, _ = model(test_batch)
        test_mse = F.mse_loss(recon, test_batch).item()
    print(f"seed {seed}: test pixel MSE {test_mse:.5f}")


def main():
    # Optional seed list, e.g. `python3 05_train_vae.py 47 48 49 50`; defaults to SEEDS
    seeds = [int(s) for s in sys.argv[1:]] or list(SEEDS)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    images = torch.load(require_images(), map_location=torch.device("cpu")).type(torch.float32)
    for seed in seeds:
        train_one_seed(seed, images)


if __name__ == "__main__":
    main()
