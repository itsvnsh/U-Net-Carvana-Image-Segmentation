import os
from contextlib import nullcontext

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm 
import torch.nn as nn 
import torch.optim as optim 
from model import UNet
from utils import (
    load_checkpoints,
    save_checkpoints,
    get_loaders,
    check_accuracy,
    save_predictions_as_imgs)

LEARNING_RATE=1e-4
DEVICE="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
BATCH_SIZE=32 if DEVICE == "cuda" else 8
NUM_EPOCHS=1
NUM_WORKERS=2 if DEVICE == "cuda" else 0
IMAGE_HEIGHT=160
IMAGE_WIDTH=240
PIN_MEMORY=DEVICE == "cuda"
LOAD_MODEL=True
TRAIN_IMG_DIR ="data/train"
TRAIN_MASK_DIR="data/train_masks"
VAL_IMG_DIR="data/val_images/"
VAL_MASK_DIR="data/val_masks"

def train(loader, model, optimizer, loss_fn, scaler):
    loop = tqdm(loader)
    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(device=DEVICE)
        targets = targets.float().unsqueeze(1).to(device=DEVICE)

        # Forward pass
        amp_ctx = torch.amp.autocast("cuda") if DEVICE == "cuda" else nullcontext()
        with amp_ctx:
            prediction = model(data)
            loss = loss_fn(prediction, targets)

        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # Update tqdm loop
        loop.set_postfix(loss=loss.item())




def main():

    # transforms
    train_transforms = A.Compose(
        [
            A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
            A.Rotate(limit=35, p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ]
    )

    val_transforms = A.Compose(
        [
            A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ]
    )

    # Create model
    model = UNet(in_channels=3, out_channels=1).to(DEVICE)

    loss_fn = nn.BCEWithLogitsLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Create loaders
    train_loader, val_loader = get_loaders(
        TRAIN_IMG_DIR,
        TRAIN_MASK_DIR,
        VAL_IMG_DIR,
        VAL_MASK_DIR,
        BATCH_SIZE,
        train_transforms,
        val_transforms,
        NUM_WORKERS,
        PIN_MEMORY,
    )

    # Load previous checkpoint
    checkpoint_path = "my_checkpoint.pth.tar"
    if LOAD_MODEL and os.path.exists(checkpoint_path):
        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE
        )

        load_checkpoints(checkpoint, model)

        check_accuracy(
            val_loader,
            model,
            device=DEVICE
        )
    elif LOAD_MODEL:
        print(f"=> Checkpoint '{checkpoint_path}' not found, starting from scratch")

    scaler = torch.amp.GradScaler("cuda") if DEVICE == "cuda" else None

    # Training
    for epoch in range(NUM_EPOCHS):

        train(
            train_loader,
            model,
            optimizer,
            loss_fn,
            scaler
        )

        checkpoint = {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }

        save_checkpoints(checkpoint)

        check_accuracy(
            val_loader,
            model,
            device=DEVICE
        )

        save_predictions_as_imgs(
            val_loader,
            model,
            folder="saved_images/",
            device=DEVICE
        )


if __name__ == "__main__":
    main()