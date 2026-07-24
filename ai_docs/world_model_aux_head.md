# World-Model Auxiliary Head (wam) — what it is and how to use it

**One sentence:** a second flow-matching head on the policy trunk that, during
training only, generates the DINOv3-B feature map of the scene **one second in
the future** — pure representation shaping, dropped entirely at inference.

## Why

The trunk latent of a behavior-cloned policy tends to encode whatever is easiest
(often a proprio echo). Forcing it to also predict *where the scene is going*
makes the latent carry object positions, geometry, and motion. In our RBY1
nav+pick+place round this was the single biggest hardware differentiator: two
byte-identical recipes (ResNet-18 encoder, proprio-dropout 0.9) — the one WITH
the aux head reached and grasped the target; the one without stopped short of
the table. Zero inference cost: the head is skipped at deployment and no DINO
runs on the robot.

## Structure

| | action head | world head (`dino_wm_future`) |
|---|---|---|
| output | 32 steps × 49-D joints | 16 spatial tokens × 768-D (4×4 grid of DINOv3-B features) |
| denoiser | CrossTransformer, 6 blocks, hidden 128 | CrossTransformer, 3 blocks, hidden 768 (width ≥ token dim) |
| conditioning | trunk latent | same trunk latent |
| objective | flow matching | flow matching (generative — futures are multi-modal) |
| at inference | runs | skipped (`auxiliary_ac_keys` + `aux_heads_at_inference=False`) |

Total loss = action flow loss + aux flow loss (summed). Gradients from the world
head flow through the trunk into the image encoder — that's the mechanism.

## How to enable (3 steps)

1. **Precompute targets** into your LeRobot dataset (adds `obs.dino_wm`,
   12,288-D = 4×4×768, per-token LayerNorm, frozen `vit_base_patch16_dinov3`):
   ```bash
   python egomimic/scripts/egoengine_process/add_dino_wm_target_v3.py \
       --input datasets/<your_set> --output datasets/<your_set>_wam
   ```
2. **Model config** (see `rby1_wb_img_proprio_act32_fpp_hd_wam3.yaml` for the
   full reference): add `auxiliary_ac_keys: {rby1: [dino_wm_future]}` and the
   `rby1_dino_wm_future` FMPolicy entry under `head_specs` (action_horizon 16 =
   the spatial tokens, act_dim 768, hidden 768).
3. **Experiment config** (see `wb_img_proprio_fpp_hd_wam.yaml`): register the
   key in the schematic as an action key
   (`dino_wm_future: {key_type: action_keys, lerobot_key: obs.dino_wm}`) and add
   the future offset on the TRAIN dataset only:
   `delta_timestamps: {"obs.dino_wm": [1.0]}`. Validation sets without the key
   are handled — the aux head is skipped when the target is absent.

Works with any image encoder: the head hangs off the trunk, not the encoder.
Composes with high proprio dropout (recommended: 0.9 + noise, see the reference
configs) — dropout starves the proprio shortcut, the aux head tells the latent
what to learn instead.

## Files in this sync

`egomimic/algo/hpt.py` (aux-key plumbing, train-only skip, missing-key guard,
per-block loss diagnostics) · `egomimic/models/{fm_policy,denoising_policy,
denoising_nets,hpt_nets}.py` · `egomimic/rldb/utils.py` (quantile-norm fallback
for sparse action dims — prevents loss explosions on near-constant joints) ·
`egomimic/utils/image_augs.py` (BatchedRandomCropRotate used by the reference
configs) · `egomimic/pl_utils/aug_image_logger.py` (aug-debug callback) ·
`add_dino_wm_target_v3.py` (target generation) · the two reference configs.
