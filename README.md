# Distorted Visual Sequence Recognition

Reading short text codes out of heavily distorted grayscale images, for the CIG
AI/ML problem statement. Each image is a 6-character code that's been buried
under noise, blur, a big black blob or two, and per-character rotation. The job
is to recover the code; the metric is character error rate (CER).

My solution is a **CRNN trained with CTC loss** — convolutions to read the
visual features, a bidirectional LSTM to read them left-to-right as a sequence,
and CTC to handle the fact that you don't know exactly where each character sits.

## Approach in short

- **Clean the labels first.** Two of the 20k labels had been mangled by excel
  (a date and a scientific-notation number). I drop those. The real alphabet
  turns out to be 31 characters — no `0/1/I/L/O`, all the ambiguous-looking
  ones were deliberately left out.
- **Augmentation matched to the distortions**, not generic. Random-erasing in
  particular stands in for the black occlusion blobs, which are the main thing
  that breaks a naive reader.
- **CRNN + CTC.** 50 time steps for a 6-char code, so there's plenty of room for
  the blank symbols CTC needs to keep doubled characters (like `522`) apart.
- Greedy CTC decode, scored with edit-distance CER on a held-out validation set.

## Files

| file | what it is |
|------|------------|
| `CIG_CRNN_MayankKumarAgrawal_23323021.ipynb` | the full solution — run this |
| `data.py`  | dataset, encoder, CER metric, augmentation (dev module) |
| `model.py` | the CRNN definition (dev module) |
| `train.py` | standalone training loop with checkpointing (dev module) |
| `eda.py`   | data exploration / label cleaning |
| `CIG_AI_ML_PS.pdf` | the original problem statement |

The notebook is self-contained — the `.py` files are how I built things up
locally before assembling the notebook, kept here to show the working.

## Running it

The dataset isn't in this repo (too big). Grab it from the challenge's drive
link and either point the notebook at a local `cig_ps/` folder or, on Colab,
upload `cig_ps.zip` to your Drive and let the notebook unzip it.

**Colab (recommended):**
1. Upload `cig_ps.zip` to the root of your Google Drive.
2. Open the notebook, set runtime to a T4 GPU, Run all.
3. It mounts Drive, unzips, trains, and writes `submission_MayankKumarAgrawal_23323021.csv`.

**Local:** put the unzipped `cig_ps/` next to the notebook and Run all. Works on
CPU/Apple MPS too, just slower (CTC falls back to CPU on MPS).

Training is checkpointed (`best.pt` / `last.pt`), so a re-run resumes instead of
starting over.

## Result

Best validation CER: **0.0003** (≈0.03% character error), exact-match accuracy
**0.998** on the held-out validation set. Of 1,999 validation codes, 1,995 were
predicted exactly right and only 4 had a single character wrong — none had more
than one. The remaining errors are, as expected, characters fully buried under
an occlusion blob.

Trained for 30 epochs on a T4 (~30 min). The one thing that mattered most was
fixing an early CTC collapse — see the note in the training section of the
notebook.
