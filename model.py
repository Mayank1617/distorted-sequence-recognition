import torch
import torch.nn as nn
from data import NUM_CLASSES, IMG_H, IMG_W, BLANK


def conv_block(cin, cout, pool=None):
    layers = [
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    ]
    if pool is not None:
        layers.append(nn.MaxPool2d(pool))
    return nn.Sequential(*layers)


class CRNN(nn.Module):
    """CNN feature extractor -> BiLSTM -> per-timestep class scores for CTC.

    width is the time axis. we pool height all the way down to 1 but keep the
    width fairly wide so there are enough frames for a 6-char code (and the
    blanks it needs between repeats).
    """

    def __init__(self, num_classes=NUM_CLASSES, rnn_hidden=256):
        super().__init__()
        self.cnn = nn.Sequential(
            conv_block(1, 64, pool=2),       # 64x100 -> 32x50  (H x W)
            conv_block(64, 128, pool=2),     # 16x25
            conv_block(128, 256),
            conv_block(256, 256, pool=(2, 1)),   # 8x25  (pool height only)
            conv_block(256, 512),
            conv_block(512, 512, pool=(2, 1)),   # 4x25
            conv_block(512, 512, pool=(2, 1)),   # 2x25
        )
        # one more height pool happens implicitly via the final adaptive step
        self.to_seq = nn.AdaptiveAvgPool2d((1, None))  # squash remaining height
        self.rnn = nn.LSTM(512, rnn_hidden, num_layers=2,
                           bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)
        # start the blank logit low. without this, ctc happily settles into
        # predicting blank everywhere and never climbs back out - found that the
        # hard way watching a run flatline at loss ~ln(num_classes).
        nn.init.constant_(self.fc.bias[BLANK], -3.0)

    def forward(self, x):
        f = self.cnn(x)                 # (B, C, H, W)
        f = self.to_seq(f)              # (B, C, 1, W)
        f = f.squeeze(2)                # (B, C, W)
        f = f.permute(0, 2, 1)          # (B, W, C)  -> W is the time axis
        seq, _ = self.rnn(f)
        out = self.fc(seq)              # (B, T, num_classes)
        return out


if __name__ == "__main__":
    m = CRNN()
    n_params = sum(p.numel() for p in m.parameters())
    print("params:", f"{n_params/1e6:.2f}M")

    x = torch.randn(4, 1, IMG_H, IMG_W)
    y = m(x)
    print("input:", tuple(x.shape), "-> output:", tuple(y.shape))
    print("timesteps T =", y.shape[1], "(need comfortably > 6 for a 6-char code)")
