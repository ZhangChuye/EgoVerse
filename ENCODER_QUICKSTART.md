# Quick Start — Vision-Encoder Development (RBY1 Whole-Body Policy)

Welcome! This branch (`rby1_encoder_dev`) contains a complete, working training
pipeline for an RBY1 whole-body policy trained from 30 human demonstrations.
**Your job: implement a new vision encoder** to replace the current ResNet-18 /
DINOv2 options, and train it with the exact same recipe so results are comparable.

Everything below runs on a **local machine** (one CUDA GPU recommended; CPU works
for smoke tests). No cluster needed.

---

## 1. What this policy is (2-minute version)

- **Input** per step: one egocentric RGB image (224×224, raw fisheye) + 22-D body
  joint angles + 12+12-D hand joints.
- **Output**: an "action chunk" — 32 future steps × 49-D whole-body motion
  (mobile-base deltas, torso, head, both arms, both hands) = 3.2 s at 10 Hz.
- **Architecture**: each modality → small stem (MLP + cross-attention → 16 tokens)
  → shared 16-block transformer trunk (HPT-style) → flow-matching action head.
- Deep reference: `ai_docs/policy_model_card.md` (architecture/IO/params),
  `ai_docs/policy_training_status.md` (all results so far).

## 2. Setup (local)

```bash
git clone git@github.com:ZhangChuye/EgoVerse.git && cd EgoVerse
git checkout rby1_encoder_dev
python3.11 -m venv venv && source venv/bin/activate     # python 3.10/3.11 both fine
pip install -r requirements.txt                          # torch 2.6.0 + torchvision 0.21.0 pinned
pip install -e .
```

## 3. Data (30 demos, ~1.4 GB zip)

Get `aria_egoposer_firm_dataset.zip` (ask Chuye — it contains the LeRobot-format
dataset `aria_egoposer_firm`: 30 episodes, 16,566 frames @10 Hz). Unpack so that:

```
EgoVerse/datasets/aria_egoposer_firm/meta/info.json   # <- this path must exist
EgoVerse/datasets/aria_egoposer_firm/data/chunk-000/episode_0000XX.parquet
```

More training + validation data is coming later; start coding against these 30.

## 4. Smoke test the pipeline (before writing any code)

CPU, ~3 min, 1 epoch × 2 batches through the FULL model with the template encoder:

```bash
python egomimic/trainHydra.py \
  --config-name=experiments/wholebody_image/wb_img_proprio_v1_custom \
  trainer=debug logger=debug \
  trainer.accelerator=cpu trainer.devices=1 trainer.strategy=auto trainer.precision=32 \
  trainer.max_epochs=1 trainer.min_epochs=1 trainer.limit_train_batches=2 trainer.limit_val_batches=0 \
  trainer.check_val_every_n_epoch=999 \
  data.train_dataloader_params.dataset1.batch_size=2 data.train_dataloader_params.dataset1.num_workers=0 \
  data.valid_dataloader_params.dataset1.batch_size=2 data.valid_dataloader_params.dataset1.num_workers=0 \
  name=smoke description=smoke \
  data.train_datasets.dataset1.datasets.rl2_lab.folder_path=$PWD/datasets/aria_egoposer_firm \
  data.valid_datasets.dataset1.datasets.eth_lab.folder_path=$PWD/datasets/aria_egoposer_firm
```

Success = `Trainer.fit stopped: max_epochs=1 reached` and a `Trainable params:` line.

## 5. Implement your encoder

Open **`egomimic/models/custom_encoders.py`** — the contract is documented at the
top and `MyEncoder` is a runnable skeleton. In one line: your module receives
`[B, 1, 1, 3, 224, 224]` (already ImageNet-normalized) and must return
`[B, num_tokens, 256]` spatial tokens. Reference implementations (`ResNet`,
`DINOv2` with LoRA/neck/MLP-head options) are in `egomimic/models/hpt_nets.py`.

Then point the config at your class: edit `encoder_specs` in
`egomimic/hydra_configs/model/experiments/wholebody_image/rby1_wb_img_proprio_act32_v1_custom.yaml`.

**Do not change the rest of the recipe** (augmentation, proprio dropout/noise/clamp,
head, optimizer) — it's what makes results comparable to the baselines. The recipe
exists for measured reasons: the aggressive random crop fixes image-shift
brittleness; the proprio noise+clamp+dropout stack fixes a "proprio cliff"
(see `ai_docs/policy_training_status.md`).

## 6. Real training (local GPU)

```bash
python egomimic/trainHydra.py \
  --config-name=experiments/wholebody_image/wb_img_proprio_v1_custom \
  name=my_encoder_v1 description=try1 \
  data.train_datasets.dataset1.datasets.rl2_lab.folder_path=$PWD/datasets/aria_egoposer_firm \
  data.valid_datasets.dataset1.datasets.eth_lab.folder_path=$PWD/datasets/aria_egoposer_firm
```

- 2000 epochs ≈ 21 h on an A40-class GPU (batch 32). For quick iterations, add
  `trainer.max_epochs=500` — the ranking between encoders is usually visible by then.
- WandB: set `logger.wandb.entity=<your_entity>` or disable with `logger=debug`.
- Checkpoints land in `logs/<name>/<description>/checkpoints/` (`last.ckpt` +
  snapshots every 200 epochs). Auto-resume: pass `ckpt_path=<...>/last.ckpt`.

## 7. Evaluate against the gate (the number that matters)

We judge encoders by an offline robustness profile — MAE (rad) of the predicted
chunk vs ground truth on dataset frames, under 4 conditions:

| condition | what it probes | reference: ResNet-18 (crop100) | best DINO (full FT) |
|---|---|---|---|
| clean | task fit | 0.0126 | 0.0119 |
| image shifted 20 px | framing robustness | 0.0128 | 0.0151 |
| proprio zeroed | vision-only capability | **0.0155** | 0.0670 |
| proprio noise 3° | wrong-proprio robustness | 0.0142 | 0.0158 |

Targets: clean ≤ 0.02, shift ≈ clean, noise ≈ clean, vision-only ≤ 0.03 (the gate
no DINO variant has passed yet — that's the interesting open problem).
Eval script template: ask Chuye for `eval_final_100.py` (loads a ckpt via
`EgoVersePolicy`, runs the 4 conditions; trivially adapted to your ckpt path).

## 8. FAQ / gotchas

- **Images are raw fisheye** — no undistortion anywhere. Don't add any.
- **Normalization happens outside your encoder** (ImageNet mean/std). Inside, the
  tensor is float, not uint8.
- The dataset's proprio equals the action at the same frame (human-retargeted
  data, no real robot state) — context in `ai_docs/policy_training_status.md`.
- `num_workers` >0 needs decent shared memory; drop to 0 if your machine complains.
- The trunk/head add ~20.5 M trainable params regardless of your encoder; keep an
  eye on the `Trainable params` printout to sanity-check what's actually training.
- Known-good dependency pins are in `requirements.txt`; timm 1.0.x is available
  if your encoder builds on timm models.
