import os
# apple's MPS backend has no CTC kernel yet, so let just that one op run on
# the CPU. everything else (the conv/rnn stack) still uses the GPU. no effect
# on cuda, where ctc is native.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import time
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import (CaptchaDataset, make_splits, collate_train, ctc_decode,
                  cer, train_tfms, eval_tfms, BLANK)
from model import CRNN

CKPT_DIR = "outputs/checkpoints"
TRAIN_IMG = "cig_ps/train_images"


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def greedy_predict(logits):
    # logits: (B, T, C) -> list of decoded strings
    idxs = logits.argmax(dim=2).cpu().numpy()
    return [ctc_decode(row) for row in idxs]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, gts = [], []
    for xb, _, _, texts in loader:
        out = model(xb.to(device))
        preds.extend(greedy_predict(out))
        gts.extend(texts)
    # exact-match accuracy is a nice human-readable companion to CER
    exact = sum(p == g for p, g in zip(preds, gts)) / len(gts)
    return cer(preds, gts), exact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sanity", action="store_true",
                    help="run a few batches only, to check the wiring")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    device = pick_device()
    print("device:", device)

    tr_df, va_df = make_splits()
    if args.sanity:
        tr_df, va_df = tr_df.iloc[:512], va_df.iloc[:256]

    tr_ds = CaptchaDataset(tr_df, TRAIN_IMG, train_tfms)
    va_ds = CaptchaDataset(va_df, TRAIN_IMG, eval_tfms)
    nw = 0 if args.sanity else 4
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                       collate_fn=collate_train, num_workers=nw, drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False,
                       collate_fn=collate_train, num_workers=nw)

    model = CRNN().to(device)
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    start_epoch, best_cer = 0, float("inf")
    last_path = os.path.join(CKPT_DIR, "last.pt")
    if os.path.exists(last_path) and not args.no_resume and not args.sanity:
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"] + 1
        best_cer = ck["best_cer"]
        print(f"resumed from epoch {start_epoch}, best_cer so far {best_cer:.4f}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        running = 0.0
        for bi, (xb, targets, lengths, _) in enumerate(tr_dl):
            xb = xb.to(device)
            out = model(xb)                       # (B, T, C)
            logp = out.log_softmax(2).permute(1, 0, 2)   # (T, B, C) for CTC
            T = logp.size(0)
            in_lens = torch.full((xb.size(0),), T, dtype=torch.long)
            loss = ctc(logp, targets, in_lens, lengths)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running += loss.item()
            if args.sanity and bi >= 3:
                break
            if bi % 40 == 0:
                print(f"  ep{epoch} batch {bi}/{len(tr_dl)} loss {loss.item():.3f}")

        sched.step()
        avg_loss = running / (bi + 1)
        val_cer, val_exact = evaluate(model, va_dl, device)
        dt = time.time() - t0
        print(f"epoch {epoch}: train_loss {avg_loss:.3f} | val_CER {val_cer:.4f} "
              f"| exact {val_exact:.3f} | {dt:.0f}s")

        if args.sanity:
            print("sanity run ok - loss computed, CER measured, gradients flowed.")
            return

        ck = {"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
              "sched": sched.state_dict(), "best_cer": best_cer}
        torch.save(ck, last_path)
        if val_cer < best_cer:
            best_cer = val_cer
            ck["best_cer"] = best_cer
            torch.save(ck, os.path.join(CKPT_DIR, "best.pt"))
            print(f"  new best CER {best_cer:.4f} -> saved best.pt")

    print("done. best val CER:", round(best_cer, 4))


if __name__ == "__main__":
    main()
