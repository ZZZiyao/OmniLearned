"""Time one JetNet30 generation batch for each planned solver and step count.

Run on a GPU compute node. This does not save generated events.
"""

from math import ceil
from time import perf_counter

import h5py
import numpy as np
import torch

from omnilearned.checkpoint import load_weights
from omnilearned.diffusion import generate
from omnilearned.runtime import make_model


checkpoint = "/pscratch/sd/x/xziyao/omnilearned_checkpoints/best_model_jetnet30_conditional_full.pt"
test_file = "/pscratch/sd/x/xziyao/omnilearned_data/jetnet30/test/test_30.h5"

if not torch.cuda.is_available():
    raise RuntimeError("Run this benchmark inside a GPU allocation with srun")

with h5py.File(test_file) as source:
    total = len(source["pid"])
    indices = np.linspace(0, total - 1, 64, dtype=np.int64)
    conditions = torch.from_numpy(np.asarray(source["global"][indices], dtype=np.float32)).cuda()
    labels = torch.from_numpy(np.asarray(source["pid"][indices], dtype=np.int64)).cuda()

saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
model = make_model(saved["config"]).cuda().eval()
load_weights(model, saved, ema=True)
device = torch.device("cuda")
kwargs = dict(
    cond=conditions,
    multiplicity=conditions[:, -1],
    dataset="jetnet30",
    device=device,
)

generate(model, labels, (64, 30, 4), nsteps=2, solver="euler", **kwargs)
torch.cuda.synchronize()
print(
    "benchmark device", torch.cuda.get_device_name(0),
    "total events", total,
    "sample mean count", float((conditions[:, -1] * 100).mean()),
    flush=True,
)

for solver, steps in (("euler", 10), ("midpoint", 10), ("euler", 100), ("midpoint", 100)):
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)
    torch.cuda.synchronize()
    started = perf_counter()
    output = generate(model, labels, (64, 30, 4), nsteps=steps, solver=solver, **kwargs)
    torch.cuda.synchronize()
    seconds = perf_counter() - started
    print(
        solver, steps,
        "seconds_per_batch", round(seconds, 3),
        "ideal_four_gpu_compute_hours", round(seconds * ceil(total / (4 * 64)) / 3600, 3),
        "finite", bool(torch.isfinite(output).all()),
        flush=True,
    )
