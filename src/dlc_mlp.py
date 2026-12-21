import time, copy
import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score


class MLP(nn.Module):
    """Fully connected intrusion detector: in -> 128 -> 64 -> 1 logit."""
    def __init__(self, n_in, hidden=(128, 64), dropout=0.2):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))          # one logit; sigmoid is inside the loss
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_proba(model, X, batch=65536):
    model.eval()
    out = [torch.sigmoid(model(torch.from_numpy(X[i:i + batch]))) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


def train_mlp(X_tr, y_tr, X_va, y_va, seed, hidden=(128, 64), dropout=0.2, lr=1e-3, weight_decay=1e-5,
              batch_size=4096, max_epochs=40, patience=5, verbose=True):
    """Own training loop with early stopping on validation PR-AUC. Returns (best model, history, info)."""
    set_seed(seed)
    model = MLP(X_tr.shape[1], hidden, dropout)
    pos_weight = torch.tensor((y_tr == 0).sum() / (y_tr == 1).sum(), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))
    Xv, yv = torch.from_numpy(X_va), torch.from_numpy(y_va.astype(np.float32))
    gen = torch.Generator().manual_seed(seed)
    best_ap, best_state, best_epoch, bad_epochs, history = -1.0, None, 0, 0, []
    t_start = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        total, n = 0.0, 0
        for i in range(0, len(perm), batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b); n += len(b)
        model.eval()
        with torch.no_grad():
            logits_v = torch.cat([model(Xv[i:i + 65536]) for i in range(0, len(Xv), 65536)])
            val_loss = loss_fn(logits_v, yv).item()
        val_ap = average_precision_score(y_va, torch.sigmoid(logits_v).numpy())
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss, "val_PR_AUC": val_ap})
        if verbose:
            print(f"seed {seed} | epoch {epoch:2d} | train loss {total / n:.4f} | val loss {val_loss:.4f} | val PR-AUC {val_ap:.5f}")
        if val_ap > best_ap:                          # early stopping on VALIDATION PR-AUC
            best_ap, best_epoch, bad_epochs = val_ap, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)                 # keep the best checkpoint
    info = {"seed": seed, "best_epoch": best_epoch, "epochs_run": epoch, "best_val_PR_AUC": best_ap,
            "train_time_s": time.time() - t_start, "pos_weight": float(pos_weight)}
    return model, history, info
