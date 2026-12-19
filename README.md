# MiniMax H3 Mask Acceleration

**English** · [简体中文](README.zh-CN.md)

An experimental ComfyUI node for masked video edits with native MiniMax H3. Keep detail around moving subjects while processing fewer background tokens in the middle transformer blocks. Useful for clothing changes and local object replacement.

**Start here** — keep your existing inpaint workflow, insert this node in the model path to your guider, and leave `mask` empty. The node reads the sampler's video denoise mask. It does not segment objects, freeze the background or replace compositing.

## Install

Use a ComfyUI build with native `MiniMaxH3Model`, packed video tokens and the `double_block` replacement interface. Run these commands from the directory containing ComfyUI, using **ComfyUI's Python environment**. Portable users should replace `python` with their bundled Python executable.

~~~bash
cd ComfyUI/custom_nodes
git clone https://github.com/knoic/ComfyUI-H3-MaskAcceleration.git
cd ComfyUI-H3-MaskAcceleration
python -m pip install -r requirements.txt
~~~

Restart ComfyUI and search for **H3 Mask Acceleration** under **MiniMax H3**. No additional model weights are needed. To update a Git installation, run `git pull --ff-only` in the node folder and restart.

## Wire the workflow

![Automatic mask wiring. The model goes through the node to BasicGuider. The edit mask travels with the latent to the sampler.](docs/wiring.svg)

1. Follow the green path. Feed the patched MODEL to BasicGuider or the sampler's model input. A connection only to BasicScheduler will **not** change the model used for denoising. Keep any required sigma shift in the model chain.
2. Follow the orange path. Use your existing H3-compatible masked latent node to send the noise mask with the latent. The lower boxes describe roles, not required node names.
3. For a manual override, connect an independent MASK aligned to the target after cropping. White protects detail. If a mask-processing node needs MODEL, branch from the model **before** acceleration to avoid a cycle. The override changes compute allocation only.

## What the node keeps

![A moving rectangle shown with a clip-wide mask union, a per-frame hard edge and a per-frame cosine falloff](docs/tokens.svg)

Orange marks the edited area, mint marks retained context and dark cells skip the selected blocks. The image shows the middle slice of a synthetic five-slice sequence. Counts cover **all five** 32 × 48 grids. The rectangle moves eight columns per slice.

| Mode | Target tokens kept | Why it changes |
|---|---:|---|
| Union + fade | 4,420 / 7,680 | Every slice protects the entire motion path. |
| Per frame, no fade | 2,460 / 7,680 | A hard transition saves the most tokens in this example. |
| Per frame + cosine fade | 2,935 / 7,680 | More context stays near the moving edge. |

These are selection counts, **not speed benchmarks**. All examples use 25% background retention, a one-token margin and temporal radius 1. The two fades span five tokens. A fixed 4 × 4 pattern varies density with distance without resampling randomly each step. Adjacent slices contribute half protection at radius 1.

Text, reference and audio rows stay in the sequence. Kept rows retain their position and modulation data. Skipped rows rejoin with their pre-skip features before the remaining blocks. This approximation can change the result.

## Controls

| Input | Default | Effect |
|---|---|---|
| `enabled` | true | Turn off for a baseline with the original model. |
| `background_keep` | 0.25 | Far-background density in increments of 1/16. Set 1 to bypass. |
| `margin_tokens` | 1 | Fully protected border in spatial tokens. |
| `fade_tokens` | 5 | Width of the transition beyond that border. Zero gives a hard edge. |
| `fade_curve` | cosine | Cosine eases both ends. Linear changes at a constant rate. |
| `temporal_radius` | 1 | Neighboring latent slices on each side. Zero disables temporal protection. |
| `per_frame_mask` | true | Process each latent slice separately. Off uses the union. |
| `start_percent` / `end_percent` | 10 / 90 | Range of network depth to thin, independent of sampler steps. |
| `full_last_steps` | 1 | Full computation at the end of a descending sigma schedule. Set 0 for single-step sampling. Requires sampler sigma metadata. |
| `invert_mask` | false | Reverse protection if the background is white. |
| `compiler_mode` | scoped | Pause AIMDO recording only for token selection, gather and restoration. Use compatibility if compilation fails. |
| `mask` | empty | Optional manual override. Values above 0.01 are protected after inversion and pooling. |

For manual video masks use a single image, one per latent slice, or an aligned pixel sequence matching H3's repeating 1/4/4/4/4 grouping. Ambiguous lengths use the union. To reproduce the older hard union mode, disable per-frame masking and set fade and radius to zero.

## Verify and troubleshoot

Illustrative paired log lines

~~~text
H3 Mask Acceleration: auto mask, target tokens 70594/95880
H3 Mask Acceleration: completed blocks [5,45), packed rows 81000/106286
~~~

The first line counts selected **target video** rows. The second confirms that blocks 5 through 44 returned a shorter **packed sequence**, including other modalities. Both counts drop by 25,286 here. A selection line alone cannot confirm completion. Check for interruptions and a successful output.

- **No reduction** — check the guider path, noise mask, inversion and final full steps. A missing automatic mask, empty mask or fully protected grid leaves all rows intact.
- **Flickering cuffs or seams** — try margin 2 and background retention 0.5. Increase temporal radius for fast movement. Preserve the original compositing mask.
- **Conflicting patches** — test without VSA, SLA, TokenStream or other forward replacements first. Overlapping block replacements and seamless tiling are unsupported.
- **Slower than expected** — compare completed runs after warm-up with the same seed, mask, resolution, frames, steps and attention backend. Measure sampling and total time separately. Weight transfers, VAE work and extra indexing can outweigh savings.
- **AIMDO** — Experimental scoped mode leaves the existing compiler setting unchanged during network blocks. If the pause API is missing, the node uses compatibility mode. That mode temporarily disables the process-wide compiler during each model call and restores it on exit. This may affect concurrent jobs. Weight streaming remains available. Verify on your GPU before comparing timings.

## Reproduce locally

From the installed node directory run `python -B smoke.py` with ComfyUI's Python. Outside `custom_nodes`, set `COMFYUI_ROOT` to your ComfyUI root. The test uses a small randomly initialized CPU model and synthetic masks. It checks row counts, full-step fallback and compiler flag restoration. It does not validate production image quality.

See [the selection and routing code](__init__.py) and [the smoke test](smoke.py).
