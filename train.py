"""Train with validation-only checkpoint selection and reproducible seeds."""
import argparse
import random
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from common import ROOT, LABEL_TO_ID, backup, write_csv, membership
from dataset import MetalDataset
from cnn import MetalCNN
from augmentation import SpecAugment

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def train(root=ROOT, epochs=30, batch_size=32, lr=0.001, seed=42, device=None):
    if epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError('epochs, batch size and learning rate must be positive.')
    root = Path(root)
    set_seed(seed)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    train_set = MetalDataset(root / 'data/clips.csv', root / 'data/splits.csv', 'train', root)
    val_set = MetalDataset(root / 'data/clips.csv', root / 'data/splits.csv', 'val', root)
    if train_set.config != val_set.config:
        raise ValueError('Train and validation audio configurations differ.')
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    model = MetalCNN(10).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    augment = SpecAugment().to(device)
    target = root / 'models/best_cnn.pth'
    target.parent.mkdir(parents=True, exist_ok=True)
    (root / 'results').mkdir(parents=True, exist_ok=True)
    backup(target)
    best, history = -1.0, []
    for epoch in range(1, epochs + 1):
        model.train()
        augment.train()
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(augment(x))
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.detach().argmax(1) == y).sum().item()
            total += len(y)
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.inference_mode():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_loss += criterion(logits, y).item() * len(y)
                val_correct += (logits.argmax(1) == y).sum().item()
                val_total += len(y)
        row = dict(epoch=epoch, train_loss=loss_sum / total, train_accuracy=correct / total,
                   val_loss=val_loss / val_total, val_accuracy=val_correct / val_total)
        history.append(row)
        print(row, flush=True)
        if row['val_accuracy'] > best:
            best = row['val_accuracy']
            torch.save(dict(model=model.state_dict(), label_mapping=LABEL_TO_ID,
                audio_config=train_set.config, best_epoch=epoch, val_accuracy=best,
                seed=seed, fitted_membership=membership(train_set.rows + val_set.rows)), target)
    write_csv(root / 'results/training_history.csv', history, list(history[0]))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, name in zip(axes, ('loss', 'accuracy')):
        for split in ('train', 'val'):
            axis.plot([r['epoch'] for r in history], [r[f'{split}_{name}'] for r in history], label=split)
        axis.set_xlabel('Epoch')
        axis.set_ylabel(name.title())
        axis.legend()
    figure.tight_layout()
    backup(root / 'results/training_curves.png')
    figure.savefig(root / 'results/training_curves.png')
    plt.close(figure)
    print(f'Best checkpoint: {target}; device={device}')
    return history

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, default=ROOT)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    train(args.project_root, args.epochs, args.batch_size, args.lr, args.seed, args.device)

if __name__ == '__main__':
    main()
