"""Smoke test for NVS3DEncoder + ConvNeck-9 and the fpp_hd_nvs3dconv config.

CPU-only (no GPU required). Run from the EgoVerse repo root:
    ./emimic/bin/python scripts_local/smoke_test_nvs3dconv.py
"""
import torch

# --- 1. encoder forward + param census ---
from egomimic.models.custom_encoders import NVS3DEncoder

enc = NVS3DEncoder(output_dim=256, conv_neck_blocks=9)
n_frozen = sum(p.numel() for p in enc.parameters() if not p.requires_grad)
n_train = sum(p.numel() for p in enc.parameters() if p.requires_grad)
print(f"frozen: {n_frozen:,}  trainable: {n_train:,}")
assert 10_000_000 < n_train < 12_000_000, "vision-path capacity off target"

x = torch.randn(2, 1, 1, 3, 224, 224)  # [B,T,N,3,H,W] ImageNet-normalized
with torch.no_grad():
    enc.eval()
    y = enc(x)
print("forward out:", tuple(y.shape))
assert y.shape == (2, 256, 256), y.shape
assert torch.isfinite(y).all()

# gradient reaches conv neck but not backbone
enc.train()
y = enc(x)
y.sum().backward()
g_neck = enc.conv_neck.inp.weight.grad
assert g_neck is not None and torch.isfinite(g_neck).all()
assert all(p.grad is None for p in enc.net.parameters())
print("grad flow OK (neck trains, backbone frozen)")

# --- 2. hydra composition of the new experiment config ---
from hydra import initialize, compose

with initialize(version_base=None, config_path="../egomimic/hydra_configs"):
    cfg = compose(config_name="experiments/wholebody_image/wb_img_proprio_fpp_hd_nvs3dconv")
e = cfg.model.robomimic_model.encoder_specs.front_img_1
print("config encoder:", e._target_, "conv_neck_blocks =", e.conv_neck_blocks)
assert e._target_.endswith("NVS3DEncoder") and e.conv_neck_blocks == 9
s = cfg.model.robomimic_model.stem_specs.rby1.state_robot0_joint_pos.specs
print("proprio dropout:", s.proprio_dropout_p, " noise_std_raw:", s.noise_std_raw, " clamp:", s.proprio_clamp)
print("name:", cfg.name, "| aug:", cfg.model.robomimic_model.train_image_augs.transforms[0]._target_)
print("ALL SMOKE TESTS PASSED")
