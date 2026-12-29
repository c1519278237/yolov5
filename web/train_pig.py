"""Train from scratch on verified PigTrack JPEGs. No downloaded model code or checkpoints."""

import hashlib
import zipfile
from pathlib import Path

import cv2
import numpy as np

HASH = {
    1: "393322cc55d0d740357394e3ba691f110f70a79710f1fe8224ce9c23a4543b16",
    3: "8d04d84a46f43a0c011469e68cd4a1bd8f2511df27095034b57aebe58df724e2",
    6: "d9669db2cf6c74cea93a86192203ab50ec52d577aee6fde98d6bacc9f02e7592",
}


def sequence(seq, start, end):
    path = Path(f"pigtrack{seq:04d}.zip")
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != HASH[seq]:
            raise ValueError(f"Bad PigTrack checksum: {path}")
    with zipfile.ZipFile(path) as z:
        rows = np.loadtxt(z.open("gt/gt.txt"), delimiter=",", dtype=np.float32)
        for index in range(start, end + 1):
            buf = z.read(f"img1/{index:08d}.jpg")
            img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
            boxes = rows[rows[:, 0] == index, 2:6].copy()
            boxes[:, :2] += boxes[:, 2:] / 2
            yield img, boxes


def train():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(5321)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    torch.backends.cudnn.allow_tf32 = True
    inputs, targets = [], []
    for seq, length in [(1, 80), (3, 246)]:
        for frame, boxes in sequence(seq, 1, length):
            assert frame.shape[:2] == (800, 1280)
            canvas = np.full((320, 320, 3), 114, np.uint8)
            canvas[60:260] = cv2.resize(frame, (320, 200), interpolation=cv2.INTER_AREA)
            inputs.append(canvas[:, :, ::-1])
            target = np.zeros((32, 4), np.float32)
            target[: len(boxes)] = boxes / 32 + [0, 7.5, 0, 0]
            targets.append(target)
    images = torch.tensor(np.stack(inputs), device=device).permute(0, 3, 1, 2).float() / 255
    truth = torch.tensor(np.stack(targets), device=device)
    print("Train frames", len(inputs))

    def block(c, d, stride=1):
        return nn.Sequential(nn.Conv2d(c, d, 3, stride, 1, bias=False), nn.BatchNorm2d(d), nn.SiLU())

    # One anchor-free head at stride 8 on 320px images. Predict cell offsets, size and presence.
    net = nn.Sequential(
        block(3, 16, 2),
        block(16, 24, 2),
        block(24, 32),
        block(32, 48, 2),
        block(48, 64),
        block(64, 64),
        block(64, 64),
        block(64, 64),
        block(64, 48),
        nn.Conv2d(48, 5, 1),
    ).to(device, memory_format=torch.channels_last)
    nn.init.constant_(net[-1].bias[4], -4.0)
    y, x = torch.meshgrid(*(torch.arange(40, device=device) + 0.5 for _ in range(2)), indexing="ij")
    grid = torch.stack([x, y], -1).reshape(1, 1600, 2)
    batch = 16
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    steps = 1600
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.003, total_steps=steps, pct_start=0.08
    )
    for step in range(steps):
        idx = torch.randint(len(inputs), (batch,), device=device)
        frames, boxes = images[idx], truth[idx]
        # Flip and translate image and boxes together, using the same sampling transform.
        sign = torch.randint(2, (batch, 1, 2), device=device) * 2 - 1
        scale = 0.86 + torch.rand(batch, 1, 1, device=device) * 0.19
        shift = (torch.rand(batch, 1, 2, device=device) - 0.5) * 2.8
        sampling = torch.cat(
            [torch.diag_embed((sign / scale)[:, 0]), (-shift * sign / scale / 20).transpose(1, 2)], 2
        )
        frames = (
            F.grid_sample(
                frames - 0.447,
                F.affine_grid(sampling, frames.size(), align_corners=False),
                align_corners=False,
            )
            + 0.447
        )
        gain = torch.rand(batch, 3, 1, 1, device=device) * 0.32 + 0.84
        frames = (frames * gain).clamp(0, 1)
        centers = (boxes[:, :, :2] - 20) * sign * scale + 20 + shift
        sizes = boxes[:, :, 2:] * scale
        dist = (grid[:, :, None] - centers[:, None]).abs().amax(-1)
        dist = dist.masked_fill(sizes[:, None, :, 0] <= 0, 100)
        nearest, which = dist.min(2)
        target = torch.cat((centers, sizes), 2).gather(1, which[:, :, None].expand(-1, -1, 4))
        pos = (nearest < 0.78).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = net(frames.contiguous(memory_format=torch.channels_last))
        pred = raw.permute(0, 2, 3, 1).reshape(batch, -1, 5).float()
        ctr = grid + pred[:, :, :2].tanh()
        wh = pred[:, :, 2:4].sigmoid() * 10
        diff = torch.cat([ctr, wh], -1) - target
        reg = (
            F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none", beta=0.25)
            * pred.new_tensor([1.0, 1.0, 0.45, 0.45])
        ).sum(-1)
        logit = pred[:, :, 4]
        cls = F.binary_cross_entropy_with_logits(logit, pos, reduction="none")
        cls = cls * (pos - logit.sigmoid()).square()
        loss = (cls + reg * pos * 0.35).sum() / pos.sum().clamp(min=1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if (step + 1) % 200 == 0:
            print(step + 1, loss.item(), torch.cuda.max_memory_allocated() // 2**20, "MiB")

    class Export(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = net.eval().cpu()
            self.register_buffer("grid", grid.cpu())

        def forward(self, image):
            pred = self.model(F.avg_pool2d(image, 2)).permute(0, 2, 3, 1).reshape(1, 1600, 5)
            xy = (self.grid + pred[:, :, :2].tanh()) * 16
            wh = pred[:, :, 2:4].sigmoid() * 160
            score = pred[:, :, 4:5].sigmoid()
            return torch.cat((xy, wh, score, torch.ones_like(score)), 2)

    torch.onnx.export(
        Export().eval(),
        torch.zeros(1, 3, 640, 640),
        "pig.onnx",
        input_names=["images"],
        output_names=["boxes"],
        opset_version=13,
    )


if __name__ == "__main__":
    train()
