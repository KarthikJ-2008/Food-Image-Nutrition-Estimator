"""Train + test a food classifier using ONLY the Food-101 data already on disk (never downloads it).

Expected layout:  <data-dir>/food-101/images/<class>/*.jpg   and   <data-dir>/food-101/meta/

Examples (run from the backend folder):
    python train.py --data-dir data --num-classes 10 --epochs 4 --batch-size 32 --workers 2
    python train.py --data-dir data --max-per-class 200 --epochs 5      # all classes, faster on CPU
    python train.py --data-dir data --epochs 8 --resume                  # continue after a crash
"""
import argparse, json, time
from pathlib import Path

import torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms as T
from sklearn.metrics import classification_report

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), T.Normalize(MEAN, STD)])
eval_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])


def build_data(a):
    root = Path(a.data_dir) / "food-101"
    if not (root / "images").is_dir() or not (root / "meta").is_dir():
        raise SystemExit(f"Food-101 not found at {root}\n"
                         f"It must contain 'images' and 'meta'. Extract food-101.tar.gz inside {a.data_dir}.")

    # download=False -> torchvision only reads what is already on disk
    full_tr = datasets.Food101(a.data_dir, split="train", transform=train_tf, download=False)
    full_va = datasets.Food101(a.data_dir, split="train", transform=eval_tf, download=False)
    test = datasets.Food101(a.data_dir, split="test", transform=eval_tf, download=False)

    n_cls = a.num_classes or len(full_tr.classes)
    classes = full_tr.classes[:n_cls]

    g = torch.Generator().manual_seed(42)
    order = torch.randperm(len(full_tr), generator=g).tolist()
    n_val = int(0.1 * len(order))
    val_idx = [i for i in order[:n_val] if full_tr._labels[i] < n_cls]

    seen, tr_idx = {}, []
    for i in order[n_val:]:
        lab = full_tr._labels[i]
        if lab >= n_cls:
            continue
        if a.max_per_class and seen.get(lab, 0) >= a.max_per_class:
            continue
        seen[lab] = seen.get(lab, 0) + 1
        tr_idx.append(i)
    te_idx = [i for i, l in enumerate(test._labels) if l < n_cls]

    print(f"classes: {n_cls} | train: {len(tr_idx)} | val: {len(val_idx)} | test: {len(te_idx)}")
    mk = lambda d, s: DataLoader(d, batch_size=a.batch_size, shuffle=s, num_workers=a.workers,
                                 pin_memory=torch.cuda.is_available())
    return (mk(Subset(full_tr, tr_idx), True), mk(Subset(full_va, val_idx), False),
            mk(Subset(test, te_idx), False), classes)


def run_epoch(model, loader, dev, loss_fn, opt=None):
    model.train(opt is not None)
    tot_loss = correct = n = 0
    t0 = time.time()
    with torch.set_grad_enabled(opt is not None):
        for i, (x, y) in enumerate(loader):
            x, y = x.to(dev), y.to(dev)
            out = model(x)
            loss = loss_fn(out, y)
            if opt:
                opt.zero_grad(); loss.backward(); opt.step()
            tot_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
            if opt and i % 20 == 0:
                print(f"  batch {i}/{len(loader)}  loss {loss.item():.3f}  ({time.time()-t0:.0f}s)", flush=True)
    return tot_loss / n, correct / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=str(Path(__file__).parent / "data"))
    p.add_argument("--num-classes", type=int, default=0, help="use only the first N classes (0 = all 101)")
    p.add_argument("--max-per-class", type=int, default=0, help="cap training images per class (0 = all 675)")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--freeze-epochs", type=int, default=2, help="epochs training only the new head")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default=str(Path(__file__).parent / "model"))
    p.add_argument("--resume", action="store_true", help="continue from model/last.pt")
    a = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)
    tr, va, te, classes = build_data(a)

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    model.to(dev)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    out = Path(a.out); out.mkdir(exist_ok=True)
    (out / "classes.json").write_text(json.dumps(classes))
    best, history, start = 0.0, [], 0
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev)
        if ck["classes"] != classes:
            raise SystemExit("last.pt was trained on different classes; run without --resume.")
        model.load_state_dict(ck["model"]); best, history, start = ck["best"], ck["history"], ck["epoch"]
        print(f"resumed after epoch {start} (best val {best:.3f})")

    for ep in range(start, a.epochs):
        head_only = ep < a.freeze_epochs
        for prm in model.features.parameters():
            prm.requires_grad = not head_only
        params = [q for q in model.parameters() if q.requires_grad]
        opt = torch.optim.AdamW(params, lr=a.lr if head_only else a.lr / 10, weight_decay=1e-4)
        t0 = time.time()
        tl, ta = run_epoch(model, tr, dev, loss_fn, opt)
        vl, vacc = run_epoch(model, va, dev, loss_fn)
        history.append(dict(epoch=ep + 1, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=vacc))
        print(f"epoch {ep+1}/{a.epochs} train {ta:.3f} val {vacc:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if vacc > best:
            best = vacc
            torch.save(model.state_dict(), out / "model.pt")
        torch.save(dict(model=model.state_dict(), epoch=ep + 1, best=best, history=history, classes=classes),
                   out / "last.pt")

    if not (out / "model.pt").exists():
        raise SystemExit("No checkpoint was saved (no epochs ran).")
    model.load_state_dict(torch.load(out / "model.pt", map_location=dev))
    model.eval()
    preds, labels, top5 = [], [], 0
    k = min(5, len(classes))
    with torch.no_grad():
        for x, y in te:
            o = model(x.to(dev)).cpu()
            preds += o.argmax(1).tolist(); labels += y.tolist()
            top5 += (o.topk(k, 1).indices == y[:, None]).any(1).sum().item()
    acc = sum(p_ == l for p_, l in zip(preds, labels)) / len(labels)
    print(f"\nTEST top-1 {acc:.4f} | top-{k} {top5/len(labels):.4f}")
    report = classification_report(labels, preds, labels=list(range(len(classes))), target_names=classes,
                                   output_dict=True, zero_division=0)
    (out / "metrics.json").write_text(json.dumps(
        dict(test_top1=acc, test_topk=top5 / len(labels), k=k, best_val=best, history=history, per_class=report), indent=1))
    print("saved:", out / "model.pt", out / "classes.json", out / "metrics.json")


if __name__ == "__main__":
    main()
