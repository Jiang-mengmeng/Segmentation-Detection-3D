import torch
import torch.optim as optim
from torch.optim import lr_scheduler
from torchvision import transforms
import time
import copy
import os
from collections import defaultdict
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import KITTIDataset
from model import ResNetUNet
from loss import dice_loss

def calc_loss(pred, target, metrics, bce_weight=0.5):
    bce = F.binary_cross_entropy_with_logits(pred, target)

    pred = F.sigmoid(pred)
    dice = dice_loss(pred, target)

    loss = bce * bce_weight + dice * (1 - bce_weight)

    metrics['bce'] += bce.data.cpu().numpy() * target.size(0)
    metrics['dice'] += dice.data.cpu().numpy() * target.size(0)
    metrics['loss'] += loss.data.cpu().numpy() * target.size(0)

    return loss

def print_metrics(metrics, epoch_samples, phase):
    outputs = []
    for k in metrics.keys():
        outputs.append("{}: {:4f}".format(k, metrics[k] / epoch_samples))

    print("{}: {}".format(phase, ", ".join(outputs)))

def train_model(model, dataloaders, optimizer, scheduler, device, num_epochs=25, save_dir='saved_models'):
    os.makedirs(save_dir, exist_ok=True)
    # Training history
    history = {'train_loss': [], 'val_loss': []}

    best_model_wts = copy.deepcopy(model.state_dict())
    best_loss = 1e10

    for epoch in range(num_epochs):
        print('Epoch {}/{}'.format(epoch, num_epochs - 1))
        print('-' * 10)

        since = time.time()

        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # Set model to training mode
            else:
                model.eval()   # Set model to evaluate mode

            metrics = defaultdict(float)
            epoch_samples = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # zero the parameter gradients
                optimizer.zero_grad()

                # forward
                # track history if only in train
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    loss = calc_loss(outputs, labels, metrics)

                    # backward + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # statistics
                epoch_samples += inputs.size(0)

            print_metrics(metrics, epoch_samples, phase)
            epoch_loss = metrics['loss'] / epoch_samples

            # Save history
            if phase == 'train':
                history['train_loss'].append(epoch_loss)
            else:
                history['val_loss'].append(epoch_loss)
                scheduler.step(epoch_loss)

            # deep copy the model
            if phase == 'val' and epoch_loss < best_loss:
                print("saving best model")
                best_loss = epoch_loss
                best_model_wts = copy.deepcopy(model.state_dict())

        print("LR", optimizer.param_groups[0]['lr'])
        time_elapsed = time.time() - since
        print('{:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

    print('Best val loss: {:4f}'.format(best_loss))
    # load best model weights
    model.load_state_dict(best_model_wts)

    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'best_loss': best_loss,
        'history': history,
    }, os.path.join(save_dir, 'final_model.pth'))

    return model

def main():
    # --- Setup ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    trans = transforms.Compose([
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # --- Dataloaders ---
    BATCH_SIZE = 4
    NUM_WORKERS = 4
    NUM_EPOCHS = 50
    print(f"Loading datasets (Batch: {BATCH_SIZE}, Workers: {NUM_WORKERS})...")
    train_set = KITTIDataset(
        images_dir='D:/jiangmengmeng/SE/Intelligence_artificielle_embarquee/Projet/dataset/dataset/images/train',
        labels_dir='D:/jiangmengmeng/SE/Intelligence_artificielle_embarquee/Projet/dataset/dataset/labels/train',
        transform=trans
    )
    val_set = KITTIDataset(
        images_dir='D:/jiangmengmeng/SE/Intelligence_artificielle_embarquee/Projet/dataset/dataset/images/val',
        labels_dir='D:/jiangmengmeng/SE/Intelligence_artificielle_embarquee/Projet/dataset/dataset/labels/val',
        transform=trans
    )
    dataloaders = {
        'train': DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS),
        'val': DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    }
    print("Datasets loaded.")

    # --- Model ---
    model = ResNetUNet(n_class=8).to(device)

    # --- Optimizer & Scheduler ---
    optimizer_ft = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    exp_lr_scheduler = lr_scheduler.ReduceLROnPlateau(optimizer_ft, mode='min', factor=0.1, patience=5)

    # --- Run Training ---
    print("Starting training...")
    model = train_model(model, dataloaders, optimizer_ft, exp_lr_scheduler, device, num_epochs=NUM_EPOCHS)

if __name__ == "__main__":
    main()