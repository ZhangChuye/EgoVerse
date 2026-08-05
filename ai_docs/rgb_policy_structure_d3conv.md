# RGB-only policy structure — frozen DINOv3-S + ConvNeck ("the 10M-parameter stuff")

For collaborators building their own encoders. This documents the **hd_d3conv**
policy — the best frozen-backbone RGB policy we have hardware evidence for — and,
more importantly, the *capacity finding* it comes from: **how many trainable
parameters a policy needs, and where they have to sit.**

Configs pushed alongside this doc:
- `egomimic/hydra_configs/model/experiments/wholebody_image/rby1_wb_img_proprio_act32_fpp_hd_d3conv.yaml`
- `egomimic/hydra_configs/experiments/wholebody_image/wb_img_proprio_fpp_hd_d3conv.yaml`

Encoder code (already on this branch): `egomimic/models/hpt_nets.py` — classes
`DINOv2` (generic frozen-ViT wrapper; despite the name it loads any timm ViT,
including DINOv3) and `ConvNeck`. Data: see `ai_docs/rgbd_data_handoff.md`
(also pushed with this commit) for everything about the corpora, incl. depth.

---

## 1. Architecture, tensor by tensor

```
image (B, 3, 224, 224) uint8→float, ImageNet-normalized
  │
  ▼
DINOv3-S/16, FROZEN  (timm: vit_small_patch16_dinov3, pretrained)
  → patch tokens (B, 196, 384)          # 14×14 grid, no grad, no BN updates
  │
  ▼
ConvNeck-9  (THE trainable vision capacity)
  1×1 conv 384→256, then 9 torchvision BasicBlocks (3×3, stride 1, BN+ReLU,
  residual) run on the 14×14 token grid, flattened back
  → (B, 196, 256)                       # ≈10.6M params ≈ ResNet-18's budget
  │
  ▼
image stem: cross-attention pooling (16 learned latents, 8 heads)
  → 16 image tokens (B, 16, 256)
  │                                      ┌ proprio stems (×3): MLP + cross-attn,
  ▼                                      │ with PROPRIO DROPOUT p=0.9 + noise
HPT trunk: 16 transformer blocks, 256-d, │ σ=0.03 — mandatory on human data
8 heads, domain embedding, action token  │ (proprio ≈ label there; see handoff §7)
  │◄─────────────────────────────────────┘
  ▼
flow-matching action head: CrossTransformer (6 blocks, hidden 128)
  → action chunk (B, 32, 49)             # 49-D layout in handoff doc §5
```

Recipe (identical across the whole hd_* family — only `encoder_specs` differs
between variants): AdamW lr 1e-4, wd 1e-4, cosine T_max 1400, batch 32, 2000
epochs, crop ~0–57 px + rot ≤5° + colour jitter, ImageNet normalize.

## 2. Parameter census (measured on the trained hd_d3conv checkpoint)

Counted from `logs/aria_fullpp/fpp_hd_d3conv_2k/checkpoints/epoch_epoch=1399.ckpt`
by walking `named_parameters()` and grouping by module (job 3654652 — exact):

| module | trainable | frozen |
|---|---|---|
| `encoders.front_img_1` — DINOv3-S backbone | 0 | **21.59M** |
| `encoders.front_img_1` — **ConvNeck-9 adapter** | **10.82M** | 0 |
| `stems.*` — image cross-attn + 3 proprio stems | 1.27M | 0 |
| `trunk` — 16 blocks, 256-d | 12.64M | 0 |
| `heads.rby1` — flow-matching CrossTransformer | 6.52M | 0 |
| **total** | **31.28M** | 21.59M |

Note the split: **20.43M** of the trainable params are the policy side
(trunk + head + stems) and **10.82M** are the vision adapter. To audit your own
model the same way, re-run `/coc/flash7/czhang883/tmp/param_census.sbatch`
against your checkpoint (it loads via `ModelWrapper.load_from_checkpoint` and
groups `named_parameters()` by requires_grad).

## 3. The point: the capacity law — and *where* the parameters must sit

Every encoder variant below shares the SAME stems/trunk/head/recipe (20.43M
trainable outside vision — measured above) and the same data. The only variable
is trainable capacity in the **vision path**. Gate = input-zero reliance (zero the image at
eval; how much does MAE degrade — ×1.0 means the policy ignores vision) plus
hardware rollouts:

| variant | vision-path trainable | clean fit | image reliance | verdict |
|---|---|---|---|---|
| hd_resnet (ResNet-18 fine-tuned) | ~11M (all of it) | 0.0241 | ×1.00 baseline | vision-clean; HW: stops short |
| hd_wam3 (ResNet-18 + aux world head) | ~11M | 0.0247 | ×1.03 | **HW winner: reaches + grasps** |
| **hd_d3conv (frozen DINOv3 + ConvNeck-9)** | **~10.6M** | 0.0249 | ×1.44 | best frozen-backbone policy |
| hd_d3lora (frozen DINOv3 + LoRA r16) | ~1.1M | — | ×1.9–2.2 | closed negative |
| tiny linear probes on frozen features | ≪1M | — | ×2.9–4.0 | worsens WITH training |

Two conclusions, which answer the Slack questions directly:

1. **"Do the HPT trunk and action heads count as trainable parameters?"**
   Yes — anything receiving gradients counts, and your ~20M of trunk+heads is
   exactly the measured policy side of every model above (20.43M). That part of
   your setup is normal and healthy.
   **But they are not a substitute for vision-path capacity**: hd_d3lora had the
   identical trainable trunk+heads and still failed the vision gates, because
   only 1.1M sat between the frozen features and the trunk. The law is
   monotone in *vision-path* trainable params, not the total.
2. **The empirical floor for a deployable policy on this data is ≈10M trainable
   in the vision path.** On a frozen backbone, `ConvNeck` is the drop-in way to
   buy that (set `conv_neck_blocks: 9` on the `DINOv2` wrapper — that's the
   whole config change vs a linear head). A fully fine-tuned small CNN is still
   slightly better than an equal-capacity adapter on frozen features
   (hd_resnet ×1.00 vs hd_d3conv ×1.44) — the frozen backbone costs some
   reliance but preserves DINO's pretrained invariances, which is the trade
   you're choosing on purpose.

So for your method at ~20M (trunk+heads): keep those trainable, and make sure
your encoder side ALSO has real trainable capacity — if your encoder is frozen,
put a ≥10M neck behind it.

## 4. Rolling out your checkpoint on the RBY1

Trainability does not gate rollout — nothing about which params trained is
visible at serve time. What matters:

- The checkpoint is self-contained (`DataSchematic` with norm stats is baked in
  via `save_hyperparameters`). Serve it directly:
  `python egomimic/scripts/serve_policy.py --checkpoint <ckpt> --port 8000`.
- Obs contract: `front_img_1` (224,224,3) uint8 + `robot0_joint_pos` (22-D
  no-wheel) + `hand_{left,right}_qpos` (12 each). Action out (1,32,49) @10 Hz,
  base block = deltas (cumsum to integrate). Details + gotchas (BGR wire
  convention, rectification if trained on rect frames): `deployment_plan.md`,
  `deployment_debug_guide.md`, and handoff doc §5/§8.
- If your model carries the wam auxiliary head: it is train-only and inert at
  serve (see `world_model_aux_head.md`) — no changes needed.
- Cheap pre-hardware check: replay a recorded episode through the serving path
  (`egomimic/scripts/test_serve_policy_client.py --dataset-folder <lerobot_ds>
  --episode-idx 0 --trajectory`) and confirm predictions track logged actions.

## 5. DINOv3 weights

`timm.create_model("vit_small_patch16_dinov3", pretrained=True)` — resolves via
HF Hub. On the cluster the weights are already cached
(`/coc/flash7/czhang883/.cache/huggingface`; export
`HF_HOME=/coc/flash7/czhang883/.cache/huggingface HF_HUB_OFFLINE=1` and it
loads with no network, which is how all training jobs run).

## 6. Camera poses / VRS / MPS — for 3DGS and camera-conditioned ideas

Short version: **no re-collection is needed** to get per-frame camera poses on
either corpus.

**Human corpus** (146 recordings, 16 GB total VRS):
- Files: `/coc/flash7/czhang883/Documents/mobile_generalist/data/pick_place_aria_vrs/`
  (four subfolders by collection; `/coc/flash7/scratch/czhang883/aria_fs_out/
  fpp_all_vrs/` is a flat symlink view of the same files).
- Streams per VRS: `camera-rgb` 2560×1920 (~10 Hz), 4× SLAM 512² greyscale,
  **on-device VIO** (`371-2`, plus high-frequency `371-3`) — full 6-DoF device
  trajectory, no MPS required — hand tracking (`371-1`), eye gaze, IMUs, and
  the full factory calibration (all camera intrinsics + extrinsics).
- Episode ↔ VRS mapping: `full_pick_and_place_hdf5/tag_manifest.tsv` +
  each demo's `source_tag` attr (handoff doc §12). HDF5 `aria_ts` is DEVICE
  time — it indexes directly into the VRS streams, no clock solve needed.
- Already-extracted shortcuts: per-depth-frame VIO poses + RGB timestamp
  indexes for the 59 glove recordings → `/coc/flash7/czhang883/tmp/human_vio/
  *.npz` (`T_world_dev` 4×4 per depth frame, 10 Hz dense path). Extraction
  script: `/coc/flash7/czhang883/tmp/extract_human_vio.sbatch` — trivially
  extended to all 146.
- **MPS**: we have an account and can submit these VRS for offline MPS
  processing (SLAM-grade trajectories + semi-dense point clouds) — turnaround
  is offline-only; MPS does NOT run in real time. For real-time deployment the
  Aria Gen 2 streams onboard VIO + hand detection live, which is the
  deploy-time substitute.
- Depth (if you want real geometry with the poses): 512² Fast-FoundationStereo
  maps for the manipulation window of every episode — handoff doc §4a.

**Teleop corpus**: no VRS exists (custom HDF5 recorder), but every row carries
`obs/vio_pose` + `vio_ts` (on-device VIO, recorded live), the SLAM images are
stored in the HDF5s, per-row 512² depth lives in the depth store, and the
RGB camera model was solved and validated to 0.43 px (handoff §4b). So
camera-conditioned training works on this corpus too.
