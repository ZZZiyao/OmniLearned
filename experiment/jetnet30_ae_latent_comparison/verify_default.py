"""Verify omitted latent_dim and explicit latent_dim=4 give identical 4x4 AE behavior."""

from pathlib import Path
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from omnilearned.runtime import make_model  # noqa: E402

baseline = yaml.safe_load((ROOT / "configs/jetnet30_small_encoder_scratch.yaml").read_text())
explicit = {**baseline, "latent_dim": 4}
torch.manual_seed(19)
old = make_model(baseline).eval()
torch.manual_seed(19)
new = make_model(explicit).eval()
assert old.state_dict().keys() == new.state_dict().keys()
assert all(torch.equal(old.state_dict()[key], new.state_dict()[key]) for key in old.state_dict())
x = torch.randn(2, 30, 4)
x[..., 2] = 2.0
y = torch.zeros(2)
with torch.no_grad():
    old_output, new_output = old(x, y), new(x, y)
for key in ("latent", "x_hat", "mask_logits"):
    assert torch.equal(old_output[key], new_output[key]), key
print("Default and explicit 4x4 models: identical weights, latent, reconstruction, and mask logits.")
