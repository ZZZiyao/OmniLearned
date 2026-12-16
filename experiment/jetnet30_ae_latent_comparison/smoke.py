"""One real JetNet30 encoder batch: forward, full reconstruction loss, backward, save/load."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from omnilearned import checkpoint  # noqa: E402
from omnilearned.runtime import make_loader, make_model, to_device  # noqa: E402
from omnilearned.utils import get_loss, get_param_groups, shadow_copy  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()
    c = yaml.safe_load(args.config.read_text())
    if args.batch is not None:
        c["batch"] = args.batch
    if c.get("mode") != "encoder" or c.get("num_feat") != 4:
        raise ValueError("This smoke test requires the four-feature pure JetNet30 encoder")
    if args.steps < 1:
        raise ValueError("steps must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU smoke test requires a CUDA allocation")

    device = torch.device(args.device)
    torch.manual_seed(42)
    model = make_model(c).to(device)
    loader = make_loader(c, "train", 0, 1)
    batch = to_device(next(iter(loader)), device)
    groups = get_param_groups(model, 0.0, c["lr"], 1.0, False, False)
    from pytorch_optimizer import Lion

    optimizer = Lion(groups, betas=(0.95, 0.98))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    scaler = torch.amp.GradScaler(device.type, enabled=False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    step_seconds = []
    for _ in range(args.steps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_start = time.monotonic()
        logs: dict[str, torch.Tensor] = {}
        optimizer.zero_grad(set_to_none=True)
        output = model(batch["X"], batch["y"], offsets=batch["offsets"])
        expected = (len(batch["y"]), c["num_tokens"], c["latent_dim"])
        assert tuple(output["latent"].shape) == expected, (output["latent"].shape, expected)
        assert tuple(output["x_hat"].shape) == (len(batch["y"]), 30, 4)
        assert tuple(output["mask_logits"].shape) == (len(batch["y"]), 30)
        assert output["z_pred"] is None and output["y_pred"] is None
        loss = get_loss(output, batch["y"], "encoder", logs=logs)
        assert torch.isfinite(loss), "Non-finite reconstruction loss"
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        optimizer.step()
        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_seconds.append(round(time.monotonic() - step_start, 3))
    ema = shadow_copy(model)
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
    else:
        peak_allocated = peak_reserved = None

    with tempfile.TemporaryDirectory(prefix="jetnet_ae_smoke_") as folder:
        target = Path(folder) / "smoke.pt"
        checkpoint.save(
            target, model, ema, optimizer, scheduler, scaler,
            epoch=1, best=float(loss.detach()), config=c,
            states=[checkpoint.rng_state()], step=args.steps,
        )
        saved = torch.load(target, map_location="cpu", weights_only=False)
        reloaded = make_model(c)
        checkpoint.load_weights(reloaded, saved, ema=True)
        assert saved["config"]["num_tokens"] == c["num_tokens"]
        saved_bytes = target.stat().st_size

    loader.dataset.close()
    result = {
        "config": str(args.config),
        "input_shape": list(output["x"].shape),
        "body_shape": list(output["x_body"].shape),
        "latent_shape": list(output["latent"].shape),
        "reconstruction_shape": list(output["x_hat"].shape),
        "mask_logits_shape": list(output["mask_logits"].shape),
        "losses": {k: float(v) for k, v in logs.items()},
        "all_gradients_finite": True,
        "checkpoint_bytes": saved_bytes,
        "ema_reload_ok": True,
        "peak_allocated_gib": round(peak_allocated / 2**30, 3) if peak_allocated is not None else None,
        "peak_reserved_gib": round(peak_reserved / 2**30, 3) if peak_reserved is not None else None,
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "step_seconds": step_seconds,
        "seconds": round(time.monotonic() - started, 2),
    }
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
