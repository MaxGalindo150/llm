"""Run the pretraining on Modal. Needs the `modal` dependency group and a Modal token (kept on the
machine that launches, never in the repository).

One time, upload the dataset built by build_pretrain_shards.py (the GPU is not billed for this):

    modal volume create --version=2 llm-data
    modal volume put llm-data /path/to/pretrain_latam_v0 /pretrain_latam_v0

Then, from the root of the repository (the training arguments go in one quoted string):

    TRAIN_GPUS=1 modal run deploy/modal_train.py --train-args "--num-iterations 20"

For a long run add `--detach` (`modal run --detach ...`), otherwise closing the terminal stops it.
The checkpoints and the log are in the `llm-runs` volume, and a stopped run resumes with
`--resume-from-step N`. TRAIN_GPUS is the number of H100s (one node), TRAIN_TIMEOUT_HOURS caps
the run so that a forgotten job cannot keep billing.
"""

import os
import shlex
import subprocess

import modal

N_GPUS = int(os.environ.get("TRAIN_GPUS", "1"))
TIMEOUT_HOURS = float(os.environ.get("TRAIN_TIMEOUT_HOURS", "2"))
DATASET = "pretrain_latam_v0"

# the versions of uv.lock
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.16.0", "kernels==0.19.3", "tokenizers==0.23.3", "numpy==2.5.5")
    # the manifest of the dataset points to the tokenizer with a path relative to the repository
    .add_local_dir("artifacts/tokenizer/v1", "/root/artifacts/tokenizer/v1")
    .add_local_python_source("src")
)

app = modal.App("llm-pretrain", image=image)
data = modal.Volume.from_name("llm-data")
runs = modal.Volume.from_name("llm-runs", create_if_missing=True, version=2)


@app.function(
    gpu=f"H100:{N_GPUS}",
    timeout=int(TIMEOUT_HOURS * 3600),
    volumes={"/data": data.with_mount_options(read_only=True), "/runs": runs},
)
def train(n_gpus: int, train_args: list[str]):
    command = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={n_gpus}",
        "-m",
        "src.training.train",
        "--dataset",
        DATASET,
        "--runs-dir",
        "/runs",
        *train_args,
    ]
    print(shlex.join(command), flush=True)
    try:
        subprocess.run(command, check=True, cwd="/root", env={**os.environ, "DATA_DIR": "/data"})
    finally:
        runs.commit()  # the final state must reach the volume even if the training fails


@app.local_entrypoint()
def main(train_args: str = ""):
    # N_GPUS comes from the environment of the launching machine: the container does not have it
    train.remote(N_GPUS, shlex.split(train_args))
