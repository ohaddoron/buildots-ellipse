import argparse, os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from .data import EllipseDataset
from .model import EllipseNet
from .utils import load_ckpt, save_json

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--img-root", default=None)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="eval.json")
    args = p.parse_args()

    ds = EllipseDataset(args.manifest, img_root=args.img_root, train=False)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False)

    model = EllipseNet(pretrained=False).to(args.device)
    load_ckpt(args.ckpt, model, None)
    model.eval()

    correct = total = 0
    with torch.no_grad():
        for xb, yb_cls, yb_reg, img_wh in tqdm(loader, desc="eval"):
            xb, yb_cls = xb.to(args.device), yb_cls.to(args.device)
            logits, _ = model(xb)
            pred_cls = logits.argmax(dim=1)
            correct += (pred_cls == yb_cls).sum().item()
            total += yb_cls.numel()
    acc = correct / max(total, 1)
    save_json(args.out, {"acc": acc})
    print({"acc": acc})

if __name__ == "__main__":
    main()
