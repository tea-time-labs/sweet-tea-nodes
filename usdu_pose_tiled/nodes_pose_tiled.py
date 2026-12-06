import torch
import gc
import comfy

from .usdu_pose_tiled import USDUpscaler, USDUMode, USDUSFMode
from .utils import tensor_to_pil

MAX_RESOLUTION = 8192

MODES = {
    "Linear": USDUMode.LINEAR.value,
    "Chess": USDUMode.CHESS.value,
    "None": USDUMode.NONE.value,
}

SEAM_FIX_MODES = {
    "None": USDUSFMode.NONE.value,
    "Band Pass": USDUSFMode.BAND_PASS.value,
    "Half Tile": USDUSFMode.HALF_TILE.value,
    "Half Tile + Intersections": USDUSFMode.HALF_TILE_PLUS_INTERSECTIONS.value,
}

def USDU_base_inputs():
    required = [
        ("image", ("IMAGE", {"tooltip": "Source image batch to upscale and refine in tiles."})),
        ("model", ("MODEL", {"tooltip": "Diffusion model used to sample each tile and seam pass."})),
        ("positive", ("CONDITIONING", {"tooltip": "Positive prompt and optional ControlNet conditioning, cropped per tile for alignment."})),
        ("negative", ("CONDITIONING", {"tooltip": "Negative prompt and optional ControlNet conditioning, cropped per tile for alignment."})),
        ("vae", ("VAE", {"tooltip": "VAE used to encode and decode each tile."})),
        ("upscale_by", ("FLOAT", {"default": 2.0, "min": 0.05, "max": 4.0, "step": 0.05, "tooltip": "Target scale multiplier applied to the input image dimensions."})),
        ("seed", ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "Random seed used for tile noise generation."})),
        ("steps", ("INT", {"default": 20, "min": 1, "max": 10000, "step": 1, "tooltip": "Number of denoising steps per tile."})),
        ("cfg", ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "tooltip": "Classifier-Free Guidance scale controlling prompt adherence."})),
        ("sampler_name", (comfy.samplers.KSampler.SAMPLERS, {"tooltip": "Sampling algorithm used during tile denoising."})),
        ("scheduler", (comfy.samplers.KSampler.SCHEDULERS, {"tooltip": "Noise schedule controlling step sigmas during sampling."})),
        ("denoise", ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Img2img denoising strength for the main tile redraw pass."})),
        ("upscale_model", ("UPSCALE_MODEL", {"tooltip": "Neural upscaler applied before tiled diffusion; falls back to Lanczos if unavailable."})),
        ("mode_type", ([k for k in MODES.keys()], {"default": "Linear", "tooltip": "Tile traversal strategy: Linear (row-major), Chess (checkerboard two-pass), or None (skip redraw)."})),
        ("tile_width", ("INT", {"default": 512, "min": 64, "max": MAX_RESOLUTION, "step": 8, "tooltip": "Core tile width in pixels for the redraw grid."})),
        ("tile_height", ("INT", {"default": 512, "min": 64, "max": MAX_RESOLUTION, "step": 8, "tooltip": "Core tile height in pixels for the redraw grid."})),
        ("mask_blur", ("INT", {"default": 8, "min": 0, "max": 64, "step": 1, "tooltip": "Gaussian blur radius in pixels used to feather tile alpha during compositing."})),
        ("tile_padding", ("INT", {"default": 32, "min": 0, "max": MAX_RESOLUTION, "step": 8, "tooltip": "Extra surrounding context in pixels included around each tile core."})),
        ("seam_fix_mode", ([k for k in SEAM_FIX_MODES.keys()], {"default": "None", "tooltip": "Optional second pass to blend tile seams: None, Band Pass, Half Tile, or Half Tile + Intersections."})),
        ("seam_fix_denoise", ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Denoising strength used during the seam-fix pass."})),
        ("seam_fix_width", ("INT", {"default": 64, "min": 0, "max": MAX_RESOLUTION, "step": 8, "tooltip": "Width in pixels of the seam mask band repaired during seam fixing."})),
        ("seam_fix_mask_blur", ("INT", {"default": 8, "min": 0, "max": 64, "step": 1, "tooltip": "Gaussian blur radius in pixels for feathering seam-fix masks."})),
        ("seam_fix_padding", ("INT", {"default": 16, "min": 0, "max": MAX_RESOLUTION, "step": 8, "tooltip": "Context padding in pixels included around each seam-fix band."})),
        ("force_uniform_tiles", ("BOOLEAN", {"default": True, "tooltip": "Expand edge tile crops to match the target tile aspect ratio before sampling."})),
        ("tiled_decode", ("BOOLEAN", {"default": False, "tooltip": "Retained for Ultimate SD Upscale compatibility; each tile is decoded individually via the VAE."})),
    ]
    optional = [
        ("custom_sampler", ("SAMPLER", {"tooltip": "Optional sampler override retained for Ultimate SD Upscale workflow compatibility (currently unused)."})),
        ("custom_sigmas", ("SIGMAS", {"tooltip": "Optional custom sigma schedule retained for Ultimate SD Upscale workflow compatibility (currently unused)."})),
    ]
    return required, optional

def USDU_locked_inputs():
    # Start from the base inputs and append the lock controls.
    required, optional = USDU_base_inputs()
    required = list(required)
    optional += [
        ("lock_padding", ("BOOLEAN", {"default": True, "tooltip": "Lock surrounding context with a latent noise mask so only the editable tile core is denoised."})),
        # -1 = match mask_blur, 0 = hard edge, >0 = explicit blur radius (pixels) for the sampler noise mask
        ("noise_mask_blur", ("INT", {"default": 0, "min": -1, "max": 256, "step": 1, "tooltip": "Blur radius in pixels for the sampler latent noise mask. Use 0 for a hard edge or -1 to match mask_blur."})),
        #  - sequential: classic alpha-composite (can leak base/original into feather bands)
        #  - normalized: tile-only weighted blend (eliminates base/original bleed-through)
        ("blend_mode", (["sequential", "normalized"], {"default": "normalized", "tooltip": "Tile compositing mode: normalized avoids base-image bleed in overlaps; sequential alpha-composites in order."})),
    ]
    return required, optional

class UltimateSDUpscalePoseTiled:
    DESCRIPTION = (
        "High-fidelity tiled upscaler with pose-aware ControlNet conditioning, row-major frontier locking "
        "for previously sampled tiles in Linear mode, normalized overlap blending, and seam-fix passes "
        "to remove ghosting and seam bleed."
    )

    @classmethod
    def INPUT_TYPES(s):
        required, optional = USDU_locked_inputs()
        return {"required": dict(required), "optional": dict(optional)}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    CATEGORY = "image/upscaling"

    def upscale(
        self,
        image,
        model,
        positive,
        negative,
        vae,
        upscale_by,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        denoise,
        upscale_model,
        mode_type,
        tile_width,
        tile_height,
        mask_blur,
        tile_padding,
        seam_fix_mode,
        seam_fix_denoise,
        seam_fix_width,
        seam_fix_mask_blur,
        seam_fix_padding,
        force_uniform_tiles,
        tiled_decode,
        lock_padding=True,
        noise_mask_blur=0,
        blend_mode="normalized",
        custom_sampler=None,
        custom_sigmas=None,
        tile_grid=None,
    ):
        # Normalize batch to [B,H,W,C]
        if image.ndim == 3:
            image = image.unsqueeze(0)

        # Convert to PIL list
        pil_images = [tensor_to_pil(image, i) for i in range(image.shape[0])]

        # Build pipeline (locked-padding sampler)
        upscaler = USDUpscaler(
            upscale_by,
            upscale_model,
            MODES[mode_type],
            tile_width,
            tile_height,
            mask_blur,
            tile_padding,
            SEAM_FIX_MODES[seam_fix_mode],
            seam_fix_denoise,
            seam_fix_width,
            seam_fix_mask_blur,
            seam_fix_padding,
            force_uniform_tiles,
            tiled_decode,
            lock_padding=lock_padding,
            noise_mask_blur=noise_mask_blur,
            blend_mode=blend_mode,
            tile_grid=tile_grid,
        )

        # One-time cleanup before heavy passes (not per tile)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Run pipeline -> list of [C,H,W] tensors
        c_hw_tensors = upscaler.process(
            model, positive, negative, vae, seed, steps, cfg,
            sampler_name, scheduler,
            denoise, pil_images
        )

        # Convert each [C,H,W] -> [H,W,C] and stack back to [B,H,W,C]
        h_w_c_tensors = [t.permute(1, 2, 0) for t in c_hw_tensors]
        out = torch.stack(h_w_c_tensors, dim=0)

        return (out,)

NODE_CLASS_MAPPINGS = {
    "UltimateSDUpscalePoseTiled": UltimateSDUpscalePoseTiled
    }

NODE_DISPLAY_NAME_MAPPINGS = {
    "UltimateSDUpscalePoseTiled": "Ultimate SD Upscale (Pose Tiled ControlNet)"
    }
