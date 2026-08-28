# AnomalyAny

This repository contains the generic execution code for the AnomalyAny image-generation pipeline. It intentionally excludes datasets, input images, masks, generated outputs, notebooks with embedded outputs, and machine-specific configuration.

## Setup

Python 3.10 and a CUDA-capable GPU are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the PyTorch build appropriate for your operating system and accelerator if the default package selected by `pip` is unsuitable.

## Run

`run.sh` forwards arguments to the Python entry point:

```bash
./run.sh \
  --prompt "a photo of an object with a visible anomaly" \
  --token_indices "[8]" \
  --seeds "[42]" \
  --output_path ./outputs
```

For image-guided generation, keep all inputs outside the repository and pass their paths at runtime:

```bash
./run.sh \
  --prompt "a photo of an object with a visible anomaly" \
  --normal_prompt "a photo of an object" \
  --detailed_prompt "a photo of an object with one clearly visible anomaly" \
  --token_indices "[8]" \
  --init_image_path /path/to/private/input.png \
  --output_path ./outputs
```

Use `python src/run.py --help` to list all options. Optional masks are supplied explicitly with `--mask_image_path` or `--attention_target_mask_path`; they must not be committed.

## Repository safety

The ignore rules exclude common dataset, image, model, notebook, output, and machine-artifact formats. Keep private inputs and generated results outside the repository or in one of the ignored directories.
