"""CPU smoke test for Adapt3R3DEncoder invalid-depth masking.

Run from the EgoVerse repo root:
    ./emimic/bin/python scripts_local/smoke_test_adapt3r_mask.py

Checks:
  1. Forward shape/finiteness with mask_invalid_depth=True on input with holes.
  2. All-valid input => masked and unmasked outputs are IDENTICAL (mask is a
     strict superset of the old behaviour when there are no holes).
  3. Holed input => masked and unmasked outputs DIFFER (mask has an effect).
  4. All-invalid frame (every depth pixel 0) => guard kicks in, output finite.
  5. return_internals exposes mask_fps with the right shape/counts.
  6. New Hydra configs (model + experiment) compose and carry the mask flags.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egomimic.models.adapt3r_3d_encoder import Adapt3R3DEncoder  # noqa: E402

torch.manual_seed(0)

INTRINSICS = [[308.05243651, 0.0, 256.0], [0.0, 308.05243651, 256.0], [0.0, 0.0, 1.0]]
EXTRINSICS = [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]

enc = Adapt3R3DEncoder(
    output_dim=256,
    hidden_dim=60,
    num_points=256,
    backbone="dino",
    dino_model="dinov2_vits14",
    dino_img_size=224,
    finetune_backbone=False,
    intrinsics=INTRINSICS,
    extrinsics=EXTRINSICS,
    image_size_orig=[512, 512],
    image_size_input=[224, 224],
    mask_invalid_depth=True,
    valid_depth_min=0.1,
)
enc.eval()

B, H, W = 3, 224, 224
rgb = torch.rand(B, 1, 1, 3, H, W)
depth = torch.full((B, 1, 1, 1, H, W), 1.5)
# Sample 0: fully valid. Sample 1: left half is a stereo hole (depth 0).
# Sample 2: EVERY pixel invalid (exercises the all-invalid NaN guard).
depth[1, ..., :, : W // 2] = 0.0
depth[2] = 0.0
x = torch.cat([rgb, depth], dim=3)

with torch.no_grad():
    tok_masked, internals = enc(x, return_internals=True)
assert tok_masked.shape == (B, 1, 256), f"bad shape {tok_masked.shape}"
assert torch.isfinite(tok_masked).all(), "NaN/Inf in masked output (guard failed?)"

mask_fps = internals["mask_fps"]
assert mask_fps is not None and mask_fps.shape == (B, 1, 256), f"bad mask {None if mask_fps is None else mask_fps.shape}"
n_valid = mask_fps.sum(dim=-1).squeeze(-1)
print(f"valid tokens per sample: {n_valid.tolist()} / 256")
assert n_valid[0].item() == 256, "fully-valid sample should have all tokens valid"
assert 0 < n_valid[1].item() < 256, "half-holed sample should be partially masked"
assert n_valid[2].item() == 256, "all-invalid sample should be guard-unmasked to 256"

# Toggle the flag on the SAME weights: eval mode + no dropout => deterministic.
enc.mask_invalid_depth = False
with torch.no_grad():
    tok_unmasked = enc(x)
enc.mask_invalid_depth = True

d_valid = (tok_masked[0] - tok_unmasked[0]).abs().max().item()
d_holed = (tok_masked[1] - tok_unmasked[1]).abs().max().item()
print(f"masked-vs-unmasked |diff|: fully-valid sample {d_valid:.2e}, holed sample {d_holed:.2e}")
assert d_valid < 1e-5, "mask must be a no-op when every pixel is valid"
assert d_holed > 1e-4, "mask should change the token when holes are present"

# Old-checkpoint compatibility: an instance unpickled WITHOUT the new attrs
# must behave exactly like mask_invalid_depth=False (getattr defaults).
del enc.mask_invalid_depth
del enc.valid_depth_min
with torch.no_grad():
    tok_legacy = enc(x)
assert torch.allclose(tok_legacy, tok_unmasked, atol=1e-6), "legacy (attr-less) path drifted"
print("legacy (old-checkpoint) path matches unmasked behaviour")

# ----- Hydra config sanity -----
from hydra import compose, initialize_config_dir  # noqa: E402

cfg_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "egomimic", "hydra_configs",
)
with initialize_config_dir(config_dir=cfg_dir, version_base=None):
    cfg = compose(config_name="experiments/wholebody_image/wb_adapt3r_human_eef_mask")
spec = cfg.model.robomimic_model.encoder_specs.front_img_1
assert spec._target_.endswith("Adapt3R3DEncoder")
assert spec.mask_invalid_depth is True and abs(spec.valid_depth_min - 0.1) < 1e-9
assert cfg.model.robomimic_model.extrinsics_key_map.front_img_1 == "eef_T"
assert cfg.model.robomimic_model.depth_key_map.front_img_1 == "aria_depth"
assert cfg.name == "RBY1_adapt3r_human_eef_mask"
print(f"config OK: name={cfg.name}, mask_invalid_depth={spec.mask_invalid_depth}, "
      f"valid_depth_min={spec.valid_depth_min}")

# Camera-frame variant (for human_fullpp_rgbd, which has no obs.eef_T).
with initialize_config_dir(config_dir=cfg_dir, version_base=None):
    cfg_cam = compose(config_name="experiments/wholebody_image/wb_adapt3r_human_mask")
spec_cam = cfg_cam.model.robomimic_model.encoder_specs.front_img_1
assert spec_cam._target_.endswith("Adapt3R3DEncoder")
assert spec_cam.mask_invalid_depth is True and abs(spec_cam.valid_depth_min - 0.1) < 1e-9
assert "extrinsics_key_map" not in cfg_cam.model.robomimic_model, "camera-frame config must NOT have extrinsics_key_map"
assert cfg_cam.model.robomimic_model.depth_key_map.front_img_1 == "aria_depth"
assert "eef_T" not in cfg_cam.data_schematic.schematic_dict.rby1, "camera-frame schematic must NOT reference eef_T"
assert cfg_cam.name == "RBY1_adapt3r_human_mask"
print(f"config OK: name={cfg_cam.name}, mask_invalid_depth={spec_cam.mask_invalid_depth}, "
      f"camera-frame (no extrinsics_key_map)")

print("ALL SMOKE TESTS PASSED")
