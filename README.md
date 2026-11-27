# AnomalyAny

This repo has the code needed to install and run the AnomalyAny image-generation pipeline. Data, generated images, notebook outputs, and machine-specific setup stay outside the repo.

## Synthetic IDC datasets

For tuples of **k normal references, one synthetic anomalous query, and an
image-grounded difference caption**, see the [synthetic IDC pipeline](docs/synthetic_idc.md).
It provides reproducible planning, resumable AnomalyAny generation, prompt-blind
vision-model or human annotation, visual verification, and accepted-only SMORER-style
JSONL manifests. Start with `python src/idc_dataset.py --help`.
The Python API also accepts image paths directly through `plan_from_paths(...)`
and `build_dataset(...)`; captioning can be configured later.

## Install

Python 3.10 and a CUDA-capable GPU are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Depending on your machine, you may want to install the matching PyTorch build first and then install the rest of the requirements.

## Run locally

`run.sh` is a small wrapper around `src/run.py`:

```bash
./run.sh \
  --prompt "a photo of an object with a visible anomaly" \
  --token_indices "[8]" \
  --seeds "[42]" \
  --output_path ./outputs
```

For image-guided runs, pass your local files at runtime:

```bash
./run.sh \
  --prompt "a photo of an object with a visible anomaly" \
  --normal_prompt "a photo of an object" \
  --detailed_prompt "a photo of an object with one clearly visible anomaly" \
  --token_indices "[8]" \
  --init_image_path /path/to/input.png \
  --output_path ./outputs
```

Optional masks can be passed with `--mask_image_path` or `--attention_target_mask_path`.

## Run with Slurm

There is a generic job file at `slurm/run.sbatch`. It includes basic GPU, CPU, memory, and time requests without assuming a particular partition, account, module system, container, or filesystem layout.

Submit a job by putting the normal `run.py` arguments after the script name:

```bash
sbatch slurm/run.sbatch \
  --prompt "a photo of an object with a visible anomaly" \
  --token_indices "[8]" \
  --seeds "[42]" \
  --output_path ./outputs
```

A few useful Slurm commands:

```bash
squeue --me                  # show your queued and running jobs
sacct -j JOB_ID              # inspect a finished or running job
scancel JOB_ID               # cancel a job
tail -f slurm-JOB_ID.out     # follow the job output
```

Change the resource values at the top of `slurm/run.sbatch` if your run needs something different. Activate the Python environment before submitting, or add your environment setup to a local copy of the job script.

## Options

Run this to see everything the entry point accepts:

```bash
python src/run.py --help
```
