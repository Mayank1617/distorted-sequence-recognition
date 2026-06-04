import os
import collections
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

DATA = "cig_ps"
TRAIN_IMG = os.path.join(DATA, "train_images")
OUT = "outputs/eda"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(os.path.join(DATA, "train-labels.csv"), index_col=0)
print("rows:", len(df))
print(df.head())

# the labels came out of excel, so a couple got auto-converted into
# dates / scientific notation. find anything that isn't a clean 6-char code.
clean = set("0123456789ABCDEFGHJKMNPQRSTUVWXYZ")
def looks_bad(t):
    t = str(t)
    return len(t) != 6 or any(c not in clean for c in t)

bad = df[df["text"].apply(looks_bad)]
print("\nsuspicious rows:")
print(bad)

df = df[~df["text"].apply(looks_bad)].reset_index(drop=True)
print("\nrows after dropping junk:", len(df))

# how often does each char show up
chars = collections.Counter("".join(df["text"]))
print("\nalphabet size:", len(chars))
print("alphabet:", "".join(sorted(chars)))

# per-position frequency - want to make sure positions aren't weirdly biased
pos_counts = [collections.Counter() for _ in range(6)]
for t in df["text"]:
    for i, c in enumerate(t):
        pos_counts[i][c] += 1

# duplicate labels? (same code on different images is fine, just curious)
dups = df["text"].duplicated().sum()
print("duplicate label strings:", dups)

# --- plots ---
# overall char frequency
order = sorted(chars)
plt.figure(figsize=(12, 4))
plt.bar(order, [chars[c] for c in order])
plt.title("character frequency (all positions)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "char_freq.png"), dpi=110)
plt.close()

# sample grid with labels
fig, axes = plt.subplots(4, 5, figsize=(15, 8))
for ax, (_, row) in zip(axes.ravel(), df.sample(20, random_state=7).iterrows()):
    im = Image.open(os.path.join(TRAIN_IMG, row["image"]))
    ax.imshow(im, cmap="gray")
    ax.set_title(row["text"], fontsize=11)
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "samples.png"), dpi=110)
plt.close()

# is it really grayscale? check if R==G==B on a handful
rgb_equal = True
brightness = []
for fn in df["image"].sample(300, random_state=1):
    arr = np.asarray(Image.open(os.path.join(TRAIN_IMG, fn)))
    if arr.ndim == 3:
        if not (np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2])):
            rgb_equal = False
    brightness.append(arr.mean())
print("\nall sampled images have R==G==B (true grayscale):", rgb_equal)
print("mean brightness range:", round(min(brightness), 1), "-", round(max(brightness), 1))

plt.figure(figsize=(7, 4))
plt.hist(brightness, bins=40)
plt.title("mean image brightness (300 samples)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "brightness.png"), dpi=110)
plt.close()

# save the cleaned labels so the rest of the pipeline uses them
df.to_csv("outputs/train_labels_clean.csv", index=False)
print("\nwrote cleaned labels -> outputs/train_labels_clean.csv")
print("plots in", OUT)
