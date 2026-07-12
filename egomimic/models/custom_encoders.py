"""Template for plugging YOUR vision encoder into the RBY1 whole-body policy.

THE CONTRACT (what the policy expects from any image encoder)
=============================================================
Input  : torch.Tensor of shape [B, T, N, 3, H, W]
         - B batch, T horizon (always 1 here), N views (always 1 here), H=W=224
         - values are ALREADY ImageNet-normalized (mean/std applied upstream in
           `hpt.py:_robomimic_to_hpt_data` via train/eval_image_augs) -> roughly
           in [-2.1, +2.6]. Do NOT re-normalize inside the encoder.
Output : torch.Tensor of shape [B, M, output_dim]
         - M = any number of "spatial tokens" (ResNet-18 emits 49 = 7x7;
           DINOv2 ViT-S/14 emits 256 = 16x16). More tokens = finer spatial detail
           for the policy's cross-attention to read.
         - output_dim MUST equal the image stem's input_dim in the model YAML
           (256 in all our configs). A sinusoid positional embedding is ADDED to
           your tokens downstream, sized dynamically from your output shape.

Wiring: reference implementations live in `egomimic/models/hpt_nets.py` —
`ResNet` (fully fine-tuned CNN) and `DINOv2` (frozen ViT + optional LoRA /
transformer-neck / residual-MLP-head capacity knobs). Copy whichever pattern is
closer to your idea.

Freezing: if you freeze part of your backbone, wrap its forward in
`torch.set_grad_enabled(...)` correctly (see DINOv2.forward — adapters INSIDE a
frozen backbone still need gradients flowing through activations) and re-assert
`.eval()` on frozen submodules in `train()` (the Lightning loop calls `.train()`
every epoch). The optimizer receives all params; frozen ones simply get no grads.

Register your encoder in the model YAML:
    encoder_specs:
      front_img_1:
        _target_: egomimic.models.custom_encoders.MyEncoder
        output_dim: 256
        # ... your kwargs
"""

import torch
import torch.nn as nn

from egomimic.models.hpt_nets import PolicyStem


class MyEncoder(PolicyStem):
    """Skeleton encoder — replace the backbone with your model.

    This minimal example: a small conv stack -> 14x14 = 196 tokens of dim
    `output_dim`. It trains end-to-end and satisfies the contract; it will NOT
    reach the reference numbers — it exists so the pipeline runs before your
    real encoder is ready.
    """

    def __init__(self, output_dim: int = 256, **kwargs) -> None:
        super().__init__(**kwargs)
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 5, stride=2, padding=2), nn.GELU(),    # 224 -> 112
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),  # 112 -> 56
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.GELU(), # 56 -> 28
            nn.Conv2d(256, 256, 3, stride=2, padding=1),            # 28 -> 14
        )
        self.proj = nn.Linear(256, output_dim)
        self.out_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, T, N, 3, H, W] (ImageNet-normalized) -> [B, M, output_dim]."""
        B, *_, H, W = x.shape
        x = x.reshape(-1, 3, H, W)                    # fold T,N into batch
        feat = self.backbone(x)                       # (B*, C, h, w)
        feat = feat.flatten(2).transpose(1, 2)        # (B*, h*w, C) = tokens
        feat = feat.reshape(B, -1, feat.shape[-1])    # unfold T,N into tokens
        return self.proj(feat)                        # (B, M, output_dim)
