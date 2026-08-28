"""
Run Stable Diffusion text-to-image generation.
Includes "Attend-and-Excite" style attention control mechanism.
Iteratively modify attention maps for selected tokens (prompt words) to increase their influence
on the generated image.

Flow:
1) Parse a RunConfig from CLI / config file via pyrallis
2) Load SD model wrapped in custom pipeline
3) Ask user (or config) which prompt token indices to "alter"
4) For each seed:
    - Set deterministic randomness via torch.Generator
    - Attach AttentionStore controller to model so attention maps are captured
    - Run pipeline with attend-and-excite args
    - Save one image per seed under the configured output directory

"""

import pprint
from pathlib import Path
from typing import List

import pyrallis
import torch
from PIL import Image

from config import RunConfig
from clip_pipeline_attend_and_excite import RelationalAttendAndExcitePipeline as AttendAndExcitePipeline
from utils import ptp_utils, vis_utils
from utils.ptp_utils import AttentionStore

import warnings

warnings.filterwarnings("ignore", category=UserWarning)


def get_experiment_output_path(config: RunConfig) -> Path:
    """Return the configured output directory."""
    config.output_path.mkdir(exist_ok=True, parents=True)
    print(f"Saving outputs to: {config.output_path}")
    return config.output_path


def get_output_stem(config: RunConfig) -> str:
    if config.init_image_path is not None:
        return Path(config.init_image_path).stem
    return "generated"


def describe_selected_tokens(
    stable: AttendAndExcitePipeline,
    prompt: str,
    anomaly_token_indices: List[int],
    object_token_indices: List[int] | None,
) -> None:
    token_idx_to_word = {
        idx: stable.tokenizer.decode(t)
        for idx, t in enumerate(stable.tokenizer(prompt)["input_ids"])
        if 0 < idx < len(stable.tokenizer(prompt)["input_ids"]) - 1
    }
    anomaly_tokens = [token_idx_to_word.get(index, "<missing>") for index in anomaly_token_indices]
    print(f"Anomaly token indices: {anomaly_token_indices} -> {anomaly_tokens}")
    if object_token_indices:
        object_tokens = [token_idx_to_word.get(index, "<missing>") for index in object_token_indices]
        print(f"Object token indices: {object_token_indices} -> {object_tokens}")


def save_final_attention_map(
    config: RunConfig,
    controller: AttentionStore,
    token_indices: List[int],
    image: Image.Image,
    output_path: Path,
) -> None:
    """Save an overlay heatmap for the selected token(s)."""
    attention_maps = ptp_utils.aggregate_attention(
        attention_store=controller,
        res=config.attention_res,
        from_where=("up", "down", "mid"),
        is_cross=True,
        select=0,
    ).detach().cpu()

    selected_maps = [attention_maps[:, :, index] for index in token_indices]
    token_attention = torch.stack(selected_maps, dim=0).mean(dim=0)
    overlay_bgr = vis_utils.show_image_relevance(token_attention, image, relevnace_res=config.attention_res)
    overlay_rgb = overlay_bgr[:, :, ::-1]
    Image.fromarray(overlay_rgb).save(output_path)


def load_model(config: RunConfig):
    """
    Load SD model wrapped in the custom attend-and-excite pipeline
    Args:
        config (RunConfig:
            Configuration object parsed by pyrallis.
            Includes flags like sd_2_1 (indicates which checkpoint to use)

    Returns:
        stable (AttendAndExcitePipeline):
            Hugging Face diffusers pipeline object that supports:
            - prompt-based generation
            - attention recording via AttentionStore
            - iterative token attention modification (attent-and-excite)
    """
    # if CUDA is available, use GPU. Else CPU (Mac)
    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

    # Select which SD base model to load
    if config.model_path:
        stable_diffusion_version = config.model_path
    elif config.sd_2_1:
        stable_diffusion_version = "stabilityai/stable-diffusion-2-1-base"
    else:
        stable_diffusion_version = "CompVis/stable-diffusion-v1-4"

    model_kwargs = {}
    if config.mixed_precision and device.type == "cuda":
        model_kwargs["torch_dtype"] = torch.float16
    if config.disable_safety_checker:
        model_kwargs["safety_checker"] = None

    # Load the pretrained pipeline weights from Hugging Face
    stable = AttendAndExcitePipeline.from_pretrained(stable_diffusion_version, **model_kwargs).to(device)
    if config.attention_slicing:
        stable.enable_attention_slicing()
    if hasattr(stable, "enable_vae_slicing"):
        stable.enable_vae_slicing()
    return stable




def get_indices_to_alter(stable, prompt: str) -> List[int]:
    """
    Interactively display token indices for the given prompt and ask user which to "alter" (i.e. apply
    attention optimization to)
    Token indices correspond to the tokenizer's tokenization of the prompt string
    Args:
        stable: loaded pipeline
        prompt (str): text prompt

    Returns:
        token_indices (List[int]): list of integer token positions in the tokenized prompt to target

    """
    # build a mapping {token_index -> decoded_token_string} for all "inner" tokens
    token_idx_to_word = {idx: stable.tokenizer.decode(t)
                         for idx, t in enumerate(stable.tokenizer(prompt)['input_ids'])
                         if 0 < idx < len(stable.tokenizer(prompt)['input_ids']) - 1}
    pprint.pprint(token_idx_to_word) # show ids and tokens to user
    # ask user to give indices
    token_indices = input("Please enter the a comma-separated list indices of the tokens you wish to "
                          "alter (e.g., 2,5): ")
    pprint.pprint(token_indices) # print selected indices
    token_indices = [int(i) for i in token_indices.split(",")]
    print(f"Altering tokens: {[token_idx_to_word[i] for i in token_indices]}")
    return token_indices




def get_indices_to_alter_new(stable, prompt: str, tokens) -> List[int]:
    """
    Non-interactive variant of get_indices_to_alter
    Instad of calling input() it receives token indices from an external caller.
    This is convenient for experiments or notebooks, where you already know which indices you want.
    Args:
        stable: loaded pipeline
        prompt (str): text prompt
        tokens: Comma-separated string of indices OR something equivalent

    Returns:
        token_indices (List[int]): list of integer token positions in the tokenized prompt to target

    """
    token_idx_to_word = {idx: stable.tokenizer.decode(t)
                         for idx, t in enumerate(stable.tokenizer(prompt)['input_ids'])
                         if 0 < idx < len(stable.tokenizer(prompt)['input_ids']) - 1}
    pprint.pprint(token_idx_to_word)
    # token_indices = input("Please enter the a comma-separated list indices of the tokens you wish to "
    #                       "alter (e.g., 2,5): ")
    # pprint.pprint(token_indices)
    token_indices = tokens
    token_indices = [int(i) for i in token_indices.split(",")]
    print(f"Altering tokens: {[token_idx_to_word[i] for i in token_indices]}")
    return token_indices




def run_on_prompt(prompt: List[str],
                  model: AttendAndExcitePipeline,
                  controller: AttentionStore,
                  token_indices: List[int],
                  seed: torch.Generator,
                  config: RunConfig) -> Image.Image:
    """
    Generate an image from a atext prompt using the Attend-and-Excite pipeline.

    Key concept is the controller (AttentionStore).
    For each diffusion iteration of the mode, the attention maps can be intercepted, recorded
    and modified during interference. The pipeline then uses these attention signals to iteratively
    adjust attention for the specified tokens.

    Args:
        prompt (List[str]): Prompt text
        model (AttendAndExcitePipeline): pipeline instance
        controller (AttentionStore): controller / recorder object.
        token_indices (List[int]): list of integer token positions in the tokenized prompt to target
        seed:
        config (RunConfig): RunConfig instance. Contains guidance, steps, thresholds, attention resolution, ...

    Returns:

    """
    # attach attention control to model so attentions are captured/controlled
    if controller is not None:
        ptp_utils.register_attention_control(model, controller)
    # call the pipeline
    outputs = model(prompt=prompt,
                    attention_store=controller,
                    indices_to_alter=token_indices,
                    attention_res=config.attention_res, # attention resolution, TODO: localization ground truth?
                    guidance_scale=config.guidance_scale, # how strongly the prompt steers the denoising
                    generator=seed,
                    num_inference_steps=config.n_inference_steps,
                    max_iter_to_alter=config.max_iter_to_alter, # only intervene early
                    run_standard_sd=config.run_standard_sd,
                    thresholds=config.thresholds,
                    # scaling is the step size of the latent update
                    scale_factor=config.scale_factor,
                    scale_range=config.scale_range,
                    smooth_attentions=config.smooth_attentions,
                    sigma=config.sigma,
                    kernel_size=config.kernel_size,
                    sd_2_1=config.sd_2_1)
    # warum wird hier der erste index genommen?
    image = outputs.images[0]
    return image




@pyrallis.wrap()
def main(config: RunConfig):
    """
    Entry point for using it via terminal

    pyrallis.wrap() automatically:
    - parses terminal args into RunConfig
    - passes that config into this function

    Flow:
    1) Load model
    2) Determine which tokens to alter (either given arg indices or interactive input)
    3) For each seed:
        - build generator
        - create attention controller
        - run either the prompt-only pipeline or the notebook-style image-guided pipeline
        - save image
    4) save one generated image per seed
    """
    stable = load_model(config)
    # Determine token indices for attention adjustment:
    # - If config.token_indices is None, ask the user interactively
    # - else use the provided indices from the config
    token_indices = get_indices_to_alter(stable,
                                         config.prompt) if config.token_indices is None else config.token_indices

    use_image_guidance = config.init_image_path is not None
    init_image = None
    attention_target_mask_path = None
    if use_image_guidance:
        if not 0 <= config.init_image_guidance_scale <= 1:
            raise ValueError(
                "init_image_guidance_scale must be in the interval [0, 1] for image-guided generation. "
                f"Got {config.init_image_guidance_scale}."
            )
        init_image = Image.open(config.init_image_path).convert("RGB")
        if config.attention_target_mask_path is not None:
            attention_target_mask_path = str(config.attention_target_mask_path)

    if config.debug_mode:
        describe_selected_tokens(stable, config.prompt, token_indices, config.object_token_indices)

    experiment_output_path = get_experiment_output_path(config)
    output_stem = get_output_stem(config)

    for seed in config.seeds:
        print(f"Seed: {seed}")

        # Create a random generator on the same device type as the model.
        model_device = next(stable.unet.parameters()).device
        generator_device = model_device.type if model_device.type == "cuda" else "cpu"
        g = torch.Generator(generator_device).manual_seed(seed)
        # create an attention controller to store attentions during generation
        controller = AttentionStore()
        # run generation with attention control
        if use_image_guidance:
            if config.normal_prompt is None or config.detailed_prompt is None:
                raise ValueError("Image-guided generation requires both normal_prompt and detailed_prompt.")
            image, _ = run_on_prompt_and_masked_image(
                prompt=[config.prompt],
                model=stable,
                controller=controller,
                token_indices=token_indices,
                init_image=init_image,
                init_image_guidance_scale=config.init_image_guidance_scale,
                mask_image=str(config.mask_image_path) if config.mask_image_path is not None else None,
                attention_target_mask_path=attention_target_mask_path,
                attention_target_mask_weight=config.attention_target_mask_weight,
                seed=g,
                config=config,
                normal_prompt=config.normal_prompt,
                detailed_prompt=config.detailed_prompt,
            )
        else:
            image = run_on_prompt(prompt=config.prompt,
                                  model=stable,
                                  controller=controller,
                                  token_indices=token_indices,
                                  seed=g,
                                  config=config)
        image_output_path = experiment_output_path / f"{output_stem}_{seed}.png"
        image.save(image_output_path)
        if config.save_attention_map:
            attention_output_path = experiment_output_path / f"{output_stem}_{seed}_attention.png"
            save_final_attention_map(
                config=config,
                controller=controller,
                token_indices=token_indices,
                image=image,
                output_path=attention_output_path,
            )
        if config.debug_mode and config.save_object_attention_map and config.object_token_indices:
            object_attention_output_path = experiment_output_path / f"{output_stem}_{seed}_object_attention.png"
            save_final_attention_map(
                config=config,
                controller=controller,
                token_indices=config.object_token_indices,
                image=image,
                output_path=object_attention_output_path,
            )




# TODO add image guidance
def run_on_prompt_and_image(prompt: List[str],
                            model: AttendAndExcitePipeline,
                            controller: AttentionStore,
                            token_indices: List[int],
                            init_image: Image.Image,
                            init_image_guidance_scale: float,
                            seed: torch.Generator,
                            config: RunConfig) -> Image.Image:
    """
    Generate an image conditioned on both ...
     - a prompt
     AND
     - an initial image (img2img-style)

     THis is similar to normal SD img2img:
     you prodive an init image and a guidance scale controlling how much the init image influences the result

    Args:
        prompt:
        model:
        controller:
        token_indices:
        init_image: starting image for img2img
        init_image_guidance_scale (float): how strongly to follow the init image
        seed:
        config:

    Returns: PIL.Image.Image: generated image

    """
    if controller is not None:
        ptp_utils.register_attention_control(model, controller)
    outputs = model(prompt=prompt,
                    attention_store=controller,
                    indices_to_alter=token_indices,
                    attention_res=config.attention_res,
                    guidance_scale=config.guidance_scale,
                    init_image=init_image,
                    init_image_guidance_scale=init_image_guidance_scale,
                    generator=seed,
                    num_inference_steps=config.n_inference_steps,
                    max_iter_to_alter=config.max_iter_to_alter,
                    run_standard_sd=config.run_standard_sd,
                    thresholds=config.thresholds,
                    scale_factor=config.scale_factor,
                    scale_range=config.scale_range,
                    smooth_attentions=config.smooth_attentions,
                    sigma=config.sigma,
                    kernel_size=config.kernel_size,
                    sd_2_1=config.sd_2_1)
    image = outputs.images[0]
    return image




def run_on_prompt_and_masked_image(prompt: List[str],
                                   model: AttendAndExcitePipeline,
                                   controller: AttentionStore,
                                   token_indices: List[int],
                                   init_image: Image.Image,
                                   init_image_guidance_scale: float,
                                   mask_image: str,
                                   attention_target_mask_path: str,
                                   attention_target_mask_weight: float,
                                   seed: torch.Generator,
                                   config: RunConfig,

                                   normal_prompt,
                                   detailed_prompt,

                                   img_prompt = None,
                                   abnormal_img = None,
                                   clip_loss = None) -> Image.Image:
    """
    Generate an image condition on:
    - prompt
    - init_image (img2img)
    - mask_image (inpainting / masked guidance)
    PLUS optional extra inputs for anomaly-related guidance and CLIP loss

    Args:
        prompt: text prompt
        model:
        controller:
        token_indices:
        init_image: base image to condition on
        init_image_guidance_scale: strength of init image constraint
        mask_image (str): path for mask image
        attention_target_mask_path (str): path to a binary mask that should attract anomaly-token attention
        attention_target_mask_weight (float): weight of the attention-target mask loss
        seed:
        config:
        normal_prompt: shallow prompt (a [object] that is [anomalous])
        detailed_prompt: shallow prompt but with lots of detail
        img_prompt: TODO?????
        abnormal_img: TODO????
        clip_loss: TODO????

    Returns:
        - image result output
        - image latent tensors
    """
    if controller is not None:
        ptp_utils.register_attention_control(model, controller)
    outputs, image_latents = model(prompt=prompt,
                                   attention_store=controller,
                                   indices_to_alter=token_indices,
                                   attention_res=config.attention_res,
                                   guidance_scale=config.guidance_scale,
                                   init_image=init_image,
                                   init_image_guidance_scale=init_image_guidance_scale,
                                   mask_image=mask_image,
                                   attention_target_mask_path=attention_target_mask_path,
                                   attention_target_mask_weight=attention_target_mask_weight,
                                   generator=seed,
                                   num_inference_steps=config.n_inference_steps,
                                   max_iter_to_alter=config.max_iter_to_alter,
                                   run_standard_sd=config.run_standard_sd,
                                   thresholds=config.thresholds,
                                   scale_factor=config.scale_factor,
                                   scale_range=config.scale_range,
                                   smooth_attentions=config.smooth_attentions,
                                   sigma=config.sigma,
                                   kernel_size=config.kernel_size,
                                   sd_2_1=config.sd_2_1,
                                   img_prompt=img_prompt,
                                   normal_prompt=normal_prompt,
                                   abnormal_img=abnormal_img,
                                   detailed_prompt=detailed_prompt,
                                   clip_loss=clip_loss)
    # image = outputs.images[0]
    # return image, image_latents
    return outputs[0], image_latents




if __name__ == '__main__':
    main()
