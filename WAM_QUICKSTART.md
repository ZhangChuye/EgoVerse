# Quick Start — Training a World-Model-Style Policy (wam)

This guide trains an RBY1 whole-body policy with the **world-model auxiliary
head**: a second flow-matching head that, during training only, predicts the
scene's DINOv3 features **one second into the future**. It costs nothing at
inference (the head is dropped) and was the decisive factor in our hardware
round — identical recipes with/without it were the difference between
*reach + grasp* and *stopping short of the table*.

Concept deep-dive: `ai_docs/world_model_aux_head.md`. Base policy/pipeline:
`ENCODER_QUICKSTART.md` (this guide assumes that setup works for you).

---

## 1. Get the code

On the GT cluster (shared filesystem — fastest):

```bash
git clone /coc/flash7/czhang883/Documents/tmp_egoverse/EgoVerse wam_egoverse
cd wam_egoverse && git checkout rby1_encoder_dev
```

Anywhere else:

```bash
git clone git@github.com:ZhangChuye/EgoVerse.git wam_egoverse
cd wam_egoverse && git checkout rby1_encoder_dev
```

Environment (same as ENCODER_QUICKSTART §2):

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

## 2. Data: add the world-model targets to your dataset

Start from any LeRobot dataset with the RBY1 keys (`obs.aria_image`,
`obs.robot0_joint_pos_no_wheel`, hands, 49-D action). One command precomputes
the targets — a new `obs.dino_wm` column (12,288-D = 4×4 spatial grid × 768-D
frozen DINOv3-B features, per-token LayerNorm):

```bash
python egomimic/scripts/egoengine_process/add_dino_wm_target_v3.py \
    --input  datasets/<your_set> \
    --output datasets/<your_set>_wam
```

Needs a GPU for reasonable speed (~10 min per 50k frames) and a timm new enough
to know `vit_base_patch16_dinov3`. The output is a full copy of the dataset —
budget ~3× the input size.

## 3. Train

The reference configs are the exact recipe of our best hardware policy
(ResNet-18 encoder, proprio-dropout 0.9 + noise, batched crop/rotate aug):

- model: `egomimic/hydra_configs/model/experiments/wholebody_image/rby1_wb_img_proprio_act32_fpp_hd_wam3.yaml`
- experiment: `egomimic/hydra_configs/experiments/wholebody_image/wb_img_proprio_fpp_hd_wam.yaml`

Smoke test first (CPU/1-GPU, minutes):

```bash
python egomimic/trainHydra.py \
    --config-name=experiments/wholebody_image/wb_img_proprio_fpp_hd_wam \
    trainer=debug logger=debug \
    data.train_datasets.dataset1.datasets.rl2_lab.folder_path=$PWD/datasets/<your_set>_wam \
    data.valid_datasets.dataset1.datasets.eth_lab.folder_path=$PWD/datasets/<your_set>_wam
```

Full training (2000 epochs, ~24–36 h on one A40-class GPU):

```bash
python egomimic/trainHydra.py \
    --config-name=experiments/wholebody_image/wb_img_proprio_fpp_hd_wam \
    data.train_datasets.dataset1.datasets.rl2_lab.folder_path=$PWD/datasets/<your_set>_wam \
    data.valid_datasets.dataset1.datasets.eth_lab.folder_path=$PWD/datasets/<your_set>_wam
```

The experiment config splits episodes automatically (`mode: train` holds out
~20% as the validation split; `mode: valid` evaluates on exactly that holdout).
Resume after interruption: append `ckpt_path=logs/<run>/checkpoints/last.ckpt`.

## 4. What to watch (wandb)

- `Train/Loss` ≈ action flow loss + aux flow loss. The aux term dominates the
  absolute level (~0.5–0.7 vs ~0.015 for actions) — the LEVEL is not comparable
  to non-wam runs, the slope is.
- `Train/rby1_loss/<block>` (base/torso/head/arms/hands) — the action head's
  per-block losses; these are the numbers to compare across runs.
- `Valid/..._mae_avg` (+ `_nav_`/`_manip_` splits) — held-out MAE every 50 epochs.
- Expect the val optimum around **ep1300–1500** (cosine LR floors at T_max=1400;
  set `model.scheduler.T_max=2000` if you want the full run to keep converging).

## 5. After training

- **Inference is wam-free automatically**: the aux head is registered under
  `auxiliary_ac_keys` and skipped at deployment — serve the checkpoint exactly
  like any other (`python egomimic/scripts/serve_policy.py --checkpoint ... --port 8000`).
  No DINO runs on the robot.
- **Pick the snapshot by validation at ~ep1400±100**, not the final epoch.
- Recommended sanity probe before hardware: run your eval twice, once with real
  proprio and once with proprio zeroed. A healthy wam+dropout policy changes
  ~nothing (ours: ×1.0 ratio); a big gap means the policy is leaning on proprio
  and will disappoint on hardware.

## 6. Using it with YOUR encoder

The head hangs off the shared trunk, not the encoder — it composes with any
image encoder from ENCODER_QUICKSTART unchanged. In your model yaml keep the
`auxiliary_ac_keys` block and the `rby1_dino_wm_future` entry from the
reference config, and swap `encoder_specs` for your own. The combination that
worked best for us: your encoder + this head + proprio dropout 0.9.
