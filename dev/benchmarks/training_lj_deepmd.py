"""deepmd-kit side of the Ar/Kr training benchmark.

    config SPLIT_ROOT STEPS SEED RUN_DIR
        Write RUN_DIR/input.json: test/fixtures/lj/input.json with this split's
        train/valid systems, STEPS updates, SEED for both networks and the sampler,
        and a checkpoint every 1000 updates (all kept).
    convert RUN_DIR
        Write RUN_DIR/checkpoints/step_N.dp for each model.ckpt-N.pt, so the
        Julia scorer evaluates them with the same metrics as the Julia runs.

Run with a Python environment that has deepmd-kit (PyTorch backend).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def config(split_root, steps, seed, run_dir):
    split_root, run_dir = Path(split_root).resolve(), Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    recipe = json.loads((ROOT / "test/fixtures/lj/input.json").read_text())
    recipe["model"]["descriptor"]["seed"] = seed
    recipe["model"]["fitting_net"]["seed"] = seed
    training = recipe["training"]
    training["training_data"]["systems"] = [str(split_root / "train")]
    training["validation_data"]["systems"] = [str(split_root / "valid")]
    training.update(numb_steps=steps, seed=seed, disp_freq=1000, save_freq=1000,
                    max_ckpt_keep=steps // 1000 + 1)
    (run_dir / "input.json").write_text(json.dumps(recipe, indent=2))


def convert(run_dir):
    from deepmd.dpmodel.utils.serialization import save_dp_model
    from deepmd.pt.utils.serialization import serialize_from_file

    run_dir = Path(run_dir)
    out = run_dir / "checkpoints"
    out.mkdir(exist_ok=True)
    for ckpt in sorted(run_dir.glob("model.ckpt-*.pt")):
        step = int(re.fullmatch(r"model\.ckpt-(\d+)\.pt", ckpt.name).group(1))
        save_dp_model(str(out / f"step_{step}.dp"), serialize_from_file(str(ckpt)))


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "config":
        split_root, steps, seed, run_dir = args
        config(split_root, int(steps), int(seed), run_dir)
    elif command == "convert":
        convert(*args)
    else:
        sys.exit(__doc__)
