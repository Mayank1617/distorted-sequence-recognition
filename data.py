import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

# the 31 glyphs that actually occur (no 0/1/I/L/O - all the ambiguous ones).
# index 0 is left for the CTC blank, so real chars start at 1.
ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
BLANK = 0
char2idx = {c: i + 1 for i, c in enumerate(ALPHABET)}
idx2char = {i + 1: c for i, c in enumerate(ALPHABET)}
NUM_CLASSES = len(ALPHABET) + 1  # + blank

# images are 200x100; squashing height to 64 keeps the text legible and
# leaves width wide enough for plenty of CTC time-steps after pooling.
IMG_H, IMG_W = 64, 200


def encode(text):
    return [char2idx[c] for c in text]


def ctc_decode(idxs):
    # collapse repeats then drop blanks - standard greedy CTC collapse
    out = []
    prev = None
    for i in idxs:
        if i != prev and i != BLANK:
            out.append(idx2char[i])
        prev = i
    return "".join(out)


def _edit_distance(a, b):
    # plain Levenshtein, used for CER
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[n]


def cer(preds, gts):
    # aggregate CER = total edits / total reference chars (how the challenge
    # measures it). returns the same number a leaderboard would.
    edits, total = 0, 0
    for p, g in zip(preds, gts):
        edits += _edit_distance(p, g)
        total += len(g)
    return edits / max(total, 1)


# train-time augmentation is deliberately matched to the distortions we saw in
# eda: random erasing stands in for the big black blobs, the rest is mild.
train_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_H, IMG_W)),
    T.RandomApply([T.GaussianBlur(3)], p=0.3),
    T.RandomAffine(degrees=4, translate=(0.02, 0.05), scale=(0.95, 1.05)),
    T.ToTensor(),
    T.Normalize(mean=[0.5], std=[0.5]),
    T.RandomErasing(p=0.4, scale=(0.02, 0.12), value=0.0),
])

eval_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_H, IMG_W)),
    T.ToTensor(),
    T.Normalize(mean=[0.5], std=[0.5]),
])


class CaptchaDataset(Dataset):
    def __init__(self, df, img_dir, transform, has_labels=True):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.has_labels = has_labels

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(os.path.join(self.img_dir, row["image"])).convert("RGB")
        x = self.transform(img)
        if not self.has_labels:
            return x, row["image"]
        target = torch.tensor(encode(row["text"]), dtype=torch.long)
        return x, target, len(target), row["text"]


def collate_train(batch):
    # CTC wants the targets concatenated with their lengths
    xs, targets, lengths, texts = zip(*batch)
    xs = torch.stack(xs)
    targets = torch.cat(targets)
    lengths = torch.tensor(lengths, dtype=torch.long)
    return xs, targets, lengths, list(texts)


def make_splits(clean_csv="outputs/train_labels_clean.csv", val_frac=0.1, seed=42):
    df = pd.read_csv(clean_csv)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_val = int(len(df) * val_frac)
    return df.iloc[n_val:].reset_index(drop=True), df.iloc[:n_val].reset_index(drop=True)


if __name__ == "__main__":
    # quick smoke test of the whole pipeline
    from torch.utils.data import DataLoader

    print("alphabet:", ALPHABET, "| num_classes (incl blank):", NUM_CLASSES)

    # round-trip a label through encode -> ctc_decode
    sample = "BU522X"
    enc = encode(sample)
    print("encode/decode round trip:", sample, "->", enc, "->", ctc_decode(enc))

    # cer sanity: identical=0, one substitution over 6 chars = 1/6
    print("cer identical:", cer(["ABC"], ["ABC"]))
    print("cer one sub /6:", round(cer(["BU522Y"], ["BU522X"]), 4))

    tr, va = make_splits()
    print("train/val sizes:", len(tr), len(va))

    ds = CaptchaDataset(tr, "cig_ps/train_images", train_tfms)
    dl = DataLoader(ds, batch_size=8, collate_fn=collate_train)
    xb, tb, lb, txt = next(iter(dl))
    print("batch image tensor:", tuple(xb.shape), "dtype", xb.dtype)
    print("targets flat len:", tb.shape, "| lengths:", lb.tolist())
    print("min/max pixel:", round(xb.min().item(), 3), round(xb.max().item(), 3))
