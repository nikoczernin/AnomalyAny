from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class RunConfig:
    # Guiding text prompt
    prompt: str
    # Optional explicit diffusers model id/path. If set, this overrides sd_2_1.
    model_path: Optional[str] = None
    # Load the diffusion model in fp16 on CUDA. Disabled by default for this older diffusers stack.
    mixed_precision: bool = False
    # Enable diffusers attention slicing to reduce peak attention memory usage.
    attention_slicing: bool = True
    # Match the notebook default and skip Stable Diffusion's NSFW safety checker.
    disable_safety_checker: bool = True
    # Whether to use Stable Diffusion v2.1
    sd_2_1: bool = False
    # Print resolved token texts and enable extra token-debug outputs.
    debug_mode: bool = False
    # Which token indices to alter with attend-and-excite
    token_indices: List[int] = None
    # Optional token indices for the object token(s), used only for visualization.
    object_token_indices: Optional[List[int]] = None
    # Which random seeds to use when generating
    seeds: List[int] = field(default_factory=lambda: [42])
    # Path to save all outputs to
    output_path: Path = Path('./outputs')
    # Number of denoising steps
    n_inference_steps: int = 50
    # Text guidance scale
    guidance_scale: float = 7.5
    # Number of denoising steps to apply attend-and-excite
    max_iter_to_alter: int = 25
    # Resolution of UNet to compute attention maps over
    attention_res: int = 16
    # Whether to run standard SD or attend-and-excite
    run_standard_sd: bool = False
    # Dictionary defining the iterations and desired thresholds to apply iterative latent refinement in
    thresholds: Dict[int, float] = field(default_factory=lambda: {0: 0.05, 10: 0.5, 20: 0.8})
    # Scale factor for updating the denoised latent z_t
    scale_factor: int = 20
    # Start and end values used for scaling the scale factor - decays linearly with the denoising timestep
    scale_range: tuple = field(default_factory=lambda: (1.0, 0.5))
    # Whether to apply the Gaussian smoothing before computing the maximum attention value for each subject token
    smooth_attentions: bool = True
    # Standard deviation for the Gaussian smoothing
    sigma: float = 0.5
    # Kernel size for the Gaussian smoothing
    kernel_size: int = 3
    # Whether to save cross attention maps for the final results
    save_cross_attention_maps: bool = False
    # Whether to save the final anomaly-token attention heatmap for each seed.
    save_attention_map: bool = False
    # Whether to save the final object-token attention heatmap for each seed.
    save_object_attention_map: bool = False
    # Optional init image for notebook-style image-guided anomaly generation
    init_image_path: Optional[Path] = None
    # Guidance strength for init image conditioning
    init_image_guidance_scale: float = 0.5
    # Optional binary mask image path for localized anomaly generation
    mask_image_path: Optional[Path] = None
    # Optional binary mask used to guide anomaly-token attention.
    attention_target_mask_path: Optional[Path] = None
    # Weight of the attention-target mask loss.
    attention_target_mask_weight: float = 1.0
    # Normal prompt used as a non-anomalous reference
    normal_prompt: Optional[str] = None
    # Detailed anomaly prompt used by the CLIP-guided refinement
    detailed_prompt: Optional[str] = None

    def __post_init__(self):
        self.output_path.mkdir(exist_ok=True, parents=True)
