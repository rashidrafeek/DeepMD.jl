"""deepmd-kit side of the water training benchmark (training_water.jl).

    config RECIPE DATA STEPS SEED EVERY RUN_DIR
        Write RUN_DIR/input.json: RECIPE (examples/water/se_e2_a/input.json) with
        DATA's data_0..2 for training and data_3 for validation, STEPS updates, SEED
        for both networks and the sampler, and a checkpoint every EVERY updates (all
        kept).
    convert RUN_DIR
        Write RUN_DIR/checkpoints/step_N.dp for each model.ckpt-N.pt, so
        training_water.jl score evaluates them with the same metrics as the Julia runs.

Run with a Python environment that has deepmd-kit (PyTorch backend).
"""
import json
import re
import sys
from pathlib import Path


def config(recipe, data, steps, seed, every, run_dir):
    data, run_dir = Path(data).resolve(), Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    recipe = json.loads(Path(recipe).read_text())
    recipe["model"]["descriptor"]["seed"] = seed
    recipe["model"]["fitting_net"]["seed"] = seed
    training = recipe["training"]
    training["training_data"]["systems"] = [str(data / f"data_{i}") for i in range(3)]
    training["validation_data"]["systems"] = [str(data / "data_3")]
    training.update(numb_steps=steps, seed=seed, disp_freq=every, save_freq=every,
                    max_ckpt_keep=steps // every + 1)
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
        recipe, data, steps, seed, every, run_dir = args
        config(recipe, data, int(steps), int(seed), int(every), run_dir)
    elif command == "convert":
        convert(*args)
    else:
        sys.exit(__doc__)
