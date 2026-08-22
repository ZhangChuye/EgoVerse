# Adapt3R handoff — file map & usage manual

**For Dennis.** Everything Adapt3R-related in this repo (branch `rby1_encoder_dev`),
organized as a menu: where each file is, what it does, and the exact commands to use
it. Context in one line: these policies train and run correctly end-to-end, and we
want an independent pass over the implementation; history and analysis live in the
git log and with Ye — this document is purely the map.

---

## 1. Code — `egomimic/models/`

| file | what it is | key entry points | you'd open it to… |
|---|---|---|---|
| `adapt3r_3d_encoder.py` | **The Adapt3R encoder.** RGB→frozen DINOv2 (or ResNet18) patch features; depth→3D lift at the patch grid; FPS; NeRF pos-enc + feature concat per point; attention-pool → 1 token for the HPT stem | class `Adapt3R3DEncoder` (`forward(x, return_internals=False)`); `set_batch_extrinsics(E)` = per-frame 4×4 extrinsics (the eef-frame mechanism); `AttentionExtractor`, `NeRFSinusoidalPosEmb`, `lift_point_cloud_batch`, `fps_pytorch` | change the encoder: backbone, hidden_dim, pos-enc, pooling, crop |
| `adapt3r_3d_encoder.md` | port notes: what was ported from upstream Adapt3R, what was intentionally left out | — | see which upstream features are TODO (scene-bounds crop, fisheye lift) |
| `dp3_encoder.py` | the DP3 baseline encoder (per-point MLP + max-pool), for side-by-side reading; `in_dim=3` xyz or `6` xyzrgb | class `DP3PointNetEncoder` | compare against the simpler encoder that shares the same stems/trunk |

### `egomimic/algo/hpt.py` — how the encoder is wired in

| mechanism | config key | what it does |
|---|---|---|
| RGBD assembly | `depth_key_map: {front_img_1: aria_depth}` | concatenates the depth obs as a 4th channel before the encoder |
| per-frame extrinsics | `extrinsics_key_map: {front_img_1: eef_T}` | pulls `obs.eef_T` (flattened 4×4 `T_eefR_rect`) from the batch and calls `encoder.set_batch_extrinsics()` right before forward |

Search anchors inside the file: `depth_key_map`, `extrinsics_key_map`, `TODO(aug)`
(the RGBD path currently skips image augmentation — relevant if you touch augs).

### `egomimic/serving/egoverse_policy.py` — inference wrapper

Forwards image + depth + extrinsics obs to the model. If a model was trained with
`extrinsics_key_map` and the obs dict lacks `eef_T`, it **raises** (by design — do
not remove; a silent fallback runs the wrong frame). Obs contract in §5.

### `egomimic/scripts/visualize_adapt3r_3d_encoder.py`

Introspection tool: runs the encoder on samples and dumps intermediates (lifted
cloud, features, pooling attention). `python egomimic/scripts/visualize_adapt3r_3d_encoder.py --help`.

---

## 2. Configs — model + experiment pairs (`egomimic/hydra_configs/`)

Every policy = one pair: `model/experiments/wholebody_image/<model>.yaml` (architecture)
+ `experiments/wholebody_image/<exp>.yaml` (data/schematic/logging). The four Adapt3R
settings, plus the DP3 reference:

| pair (model / experiment) | policy | image input | dataset (cluster, §4) |
|---|---|---|---|
| `rby1_adapt3r_human` / `wb_adapt3r_human` | camera-frame Adapt3R, human corpus | colour-rect + depth | `human_fullpp_rgbd` |
| `rby1_adapt3r_human_eef` / `wb_adapt3r_human_eef` | **eef-frame Adapt3R** (cloud re-expressed in right-eef frame per step) | colour-rect + depth + `eef_T` | `human_fullpp_rgbd_eef` |
| `rby1_adapt3r_slamrect` / `wb_adapt3r_slamrect` | grey Adapt3R, teleop corpus | grey-rect ×3 + depth | `rby1_teleop_slamrect_rgbd` |
| `rby1_adapt3r_tel_colour` / `wb_adapt3r_tel_colour` | colour Adapt3R, teleop corpus | colour-rect + depth | `rby1_teleop_colour_rgbd` |
| `rby1_dp3_pcd1024` / `wb_dp3_human_glass` | DP3 reference (1024-pt cloud) | point cloud only | `human_dp3_robotglass` |

The only differences between the two human Adapt3R pairs: `extrinsics_key_map` in the
model yaml + the `eef_T` schematic entry + the dataset. Diff them to see the whole
eef mechanism surface.

---

## 3. Recipes — the commands

```bash
source emimic/bin/activate   # or your checkout+env

# TRAIN (example: camera-frame human Adapt3R)
DS=/coc/flash7/czhang883/Documents/EgoVerse/datasets/human_fullpp_rgbd
python egomimic/trainHydra.py --config-name=experiments/wholebody_image/wb_adapt3r_human \
  name=RBY1_adapt3r_human description=my_variant \
  data.train_datasets.dataset1.datasets.rl2_lab.folder_path=$DS \
  data.valid_datasets.dataset1.datasets.eth_lab.folder_path=$DS
# eef variant: swap config name to wb_adapt3r_human_eef and DS to human_fullpp_rgbd_eef

# QUICK DEBUG RUN (minutes, no wandb)
python egomimic/trainHydra.py --config-name=... trainer=debug logger=debug ...same overrides...

# RESUME
...same command... ckpt_path=logs/<name>/<desc>/checkpoints/last.ckpt

# SERVE a checkpoint
python egomimic/scripts/serve_policy.py --checkpoint <ckpt> --port 8002

# REPLAY through the real serving path (no hardware; the standard smoke test)
python egomimic/scripts/test_serve_policy_client.py \
  --dataset-folder $DS --episode-idx 0 --max-steps 30 --trajectory

# LOAD in python (torch>=2.6 needs weights_only=False; dinov2 import fix is automatic in serve_policy)
python - <<'PY'
import torch; _o=torch.load; torch.load=lambda *a,**k:_o(*a,**{**k,"weights_only":False})
torch.hub.load("facebookresearch/dinov2","dinov2_vits14",pretrained=False)  # makes 'dinov2' importable
from egomimic.pl_utils.pl_model import ModelWrapper
m=ModelWrapper.load_from_checkpoint("<ckpt>", map_location="cpu")
PY
```

Protocol knobs you should NOT change if numbers are meant to be comparable to ours:
`valid_ratio` (20% episode holdout, seed 42), 2000 epochs, optimizer/T_max as-is.
Gate metric: `Valid/rby1_actions_joint_base_torso_head_arm_hand_mae_avg` (+ `_manip_`).

---

## 4. Cluster artifacts (group-readable, `coc-skynet-access`)

Root: `/coc/flash7/czhang883/Documents/EgoVerse/`

### Datasets (LeRobot format; parquet rows, PNG-bytes images)

| dataset | rows | obs keys beyond proprio/actions | for |
|---|---|---|---|
| `datasets/human_fullpp_rgbd` (14 G) | 135 eps / 53,664 | `obs.aria_image` (224² RGB), `obs.aria_depth` (50176 flat, metres) | camera-frame human Adapt3R |
| `datasets/human_fullpp_rgbd_eef` (14 G) | same rows | + `obs.eef_T` (16 = flattened 4×4 `T_eefR_rect`) | eef-frame variant |
| `datasets/rby1_teleop_slamrect_rgbd` (846 M) | 63 / 7,003 | grey image + depth | teleop grey Adapt3R |
| `datasets/rby1_teleop_colour_rgbd` (~1 G) | 63 / 7,003 | colour image + depth | teleop colour Adapt3R |
| `datasets/human_dp3_robotglass` (838 M) | 135 / 53,664 | `obs.aria_pcd` (3072 = 1024×3) | DP3 reference |

All proprio: `obs.robot0_joint_pos_no_wheel` (22), `obs.hand_{left,right}_qpos` (12+12).
Action target: `actions.joint_base_torso_head_arm_hand` (49) — NOT `actions.joint`
(both exist, they differ). Full data spec: `ai_docs/rgbd_data_handoff.md` (this repo).

### Checkpoints (final ep1999 in each; also best-epoch snapshots on the xx99 grid)

| run dir | policy |
|---|---|
| `logs/RBY1_adapt3r_human/adapt3r_human_2k/checkpoints/` | camera-frame human |
| `logs/RBY1_adapt3r_human_eef/adapt3r_human_eef_2k/checkpoints/` | eef-frame human |
| `logs/RBY1_adapt3r_slamrect/adapt3r_slamrect_2k/checkpoints/` | teleop grey |
| `logs/RBY1_adapt3r_tel_colour/adapt3r_tel_colour_rgb_2k/checkpoints/` | teleop colour |
| `logs/RBY1_dp3_human_glass/dp3_human_glass_2k/checkpoints/` | DP3 reference |

### Ready-made probe scripts (`/coc/flash7/czhang883/tmp/`, sbatch, self-contained)

| script | what it measures | output |
|---|---|---|
| `a3r_depth_probe.sbatch` | val MAE under depth perturbations (zero / offset / scale / holes) for any ckpt | log table |
| `attn_new4.sbatch` | attention/selection visualization incl. the encoder-internal pooling hook, overlaid on frames | PNG montage |
| `param_census.sbatch` | trainable/frozen params per module for any ckpt | log table |
| `dryrun_ref.sbatch` | reference replay MAE through the serving path | log numbers |

Each is a template: edit the `CKPT`/dataset lines at the top, `sbatch` it.

---

## 5. Obs contracts (what the served policies expect)

```python
# camera-frame Adapt3R (human or teleop)
obs = {"front_img_1": (224,224,3) uint8,      # BGR on the wire; server flips to RGB
       "aria_depth":  (224,224) float32,      # METRES, 0=invalid, NEAREST-resized only
       "robot0_joint_pos": (22,), "hand_left_qpos": (12,), "hand_right_qpos": (12,)}
# eef-frame variant: ADD
obs["eef_T"] = (16,) float32                  # row-major flattened 4x4 T_eefR_rect
# (missing eef_T on an eef-trained model => server raises, on purpose)
```
Output: `(1, 32, 49)` action chunk @10 Hz; `[0:3]` base deltas (cumsum in frame-0
heading), rest absolute joint targets. Human-corpus caveat: rows are 60 Hz labeled
10 Hz → policies replay at ~1/6 human speed (expected, not a bug).

*Handed off 2026-08-22 · branch `rby1_encoder_dev` · questions → Ye.*
