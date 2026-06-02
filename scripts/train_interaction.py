import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.fight_detection.model import PoseSequenceLSTM


def main(args: argparse.Namespace) -> None:
    x = np.load(args.features).astype(np.float32)
    y = np.load(args.labels).astype(np.int64)
    if len(x) != len(y):
        raise ValueError("Feature and label counts do not match.")
    if x.ndim != 3:
        raise ValueError("Expected features shape [N, sequence_length, feature_dim].")

    indices = np.arange(len(y))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=args.val_split,
        random_state=args.seed,
        stratify=y,
    )

    train_x = torch.from_numpy(x[train_idx])
    train_y = torch.from_numpy(y[train_idx])
    val_x = torch.from_numpy(x[val_idx])
    val_y = torch.from_numpy(y[val_idx])

    train_ds = TensorDataset(train_x, train_y)
    val_ds = TensorDataset(val_x, val_y)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    feature_dim = int(x.shape[-1])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PoseSequenceLSTM(
        input_size=feature_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_classes=2,
        dropout=args.dropout,
    ).to(device)

    class_counts = np.bincount(y[train_idx], minlength=2).astype(np.float32)
    class_weights = class_counts.sum() / np.maximum(class_counts, 1.0)
    class_weights = class_weights / class_weights.sum() * 2.0
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    best_state = None
    best_f1 = -1.0

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}"):
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        y_true, y_pred = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                val_loss += criterion(logits, yb).item()
                pred = torch.argmax(logits, dim=1)
                y_true.extend(yb.cpu().tolist())
                y_pred.extend(pred.cpu().tolist())

        current_f1 = f1_score(y_true, y_pred, zero_division=0)
        print(
            f"Epoch {epoch + 1}: "
            f"train_loss={train_loss / max(1, len(train_loader)):.4f}, "
            f"val_loss={val_loss / max(1, len(val_loader)):.4f}, "
            f"val_f1={current_f1:.4f}"
        )
        print(
            classification_report(
                y_true,
                y_pred,
                target_names=["non_fight", "fight"],
                zero_division=0,
            )
        )
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_dim": feature_dim,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "best_val_f1": best_f1,
            "class_weights": class_weights.tolist(),
            "val_split": args.val_split,
            "seed": args.seed,
        },
        output,
    )
    print(f"Saved interaction model to {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train multi-person interaction fight detector.")
    parser.add_argument("--features", default="data/processed/interaction_features.npy")
    parser.add_argument("--labels", default="data/processed/interaction_labels.npy")
    parser.add_argument("--output", default="models/interaction_lstm.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())

