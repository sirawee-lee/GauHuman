<div align="center">

<h1>GauHuman: Articulated Gaussian Splatting from Monocular Human Videos</h1>

<div>
    <a href="https://skhu101.github.io" target="_blank">Shoukang Hu</a>;
    <a href="https://liuziwei7.github.io/" target="_blank">Ziwei Liu</a>
</div>
<div>
    S-Lab, Nanyang Technological University
</div>
<div>
    CVPR 2024
</div>

<div style="width: 70%; text-align: center; margin:auto;">
    <img style="width:100%" src="assets_img/training_speed.gif"><br>
    <em>GauHuman learns articulated Gaussian Splatting from monocular videos with both <strong>fast training</strong> (1~2 minutes) and <strong>real-time rendering</strong> (up to 189 FPS).</em>
</div>

:open_book: For more visual results, go checkout our <a href="https://skhu101.github.io/GauHuman" target="_blank">project page</a>

This repository will contain the official implementation of _GauHuman: Articulated Gaussian Splatting from Monocular Human Videos_.

<div align="left">

## :mega: Updates
[12/2023] Training and inference codes for ZJU-Mocap_refine and MonoCap are released.

## :desktop_computer: Requirements
<!-- --- -->
NVIDIA GPUs are required for this project.
We recommend using anaconda to manage the python environments.

```bash
    conda create --name gauhuman python=3.8
    conda activate gauhuman
    conda install pytorch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 pytorch-cuda=11.8 -c pytorch -c nvidia
    pip install submodules/diff-gaussian-rasterization
    pip install submodules/simple-knn
    pip install --upgrade https://github.com/unlimblue/KNN_CUDA/releases/download/0.2/KNN_CUDA-0.2-py3-none-any.whl
    pip install -r requirement.txt
```

Tips: We implement the [alpha mask loss version](https://github.com/ashawkey/diff-gaussian-rasterization) based on the official [diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization/tree/59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d).

## Set up Dataset
<!-- --- -->

Please follow instructions of [Instant-NVR](https://github.com/zju3dv/instant-nvr/blob/master/docs/install.md#set-up-datasets) to download ZJU-Mocap-Refine and MonoCap dataset.


## Download SMPL Models

Register and download SMPL models [here](https://smplify.is.tue.mpg.de/download.php). Put the downloaded models in the folder smpl_models. Only the neutral one is needed. The folder structure should look like

```
./
├── ...
└── assets/
    ├── SMPL_NEUTRAL.pkl
```

## :train: Training
<!-- --- -->

### Training command on ZJU_MoCap_refine dataset
```bash
bash run_zju_mocap_refine.sh
```

### Training command on MonoCap dataset
```bash
bash run_monocap.sh
```

## :running_woman: Evaluation
<!-- --- -->

### Evaluation command on ZJU_MoCap_refine dataset
```bash
bash eval_zju_mocap_refine.sh
```

### Evaluation command on MonoCap dataset
```bash
bash eval_monocap.sh
```

## :dancer: Text/Speech-to-Animation Pipeline (MDM → GauHuman)

Generate motion from a text prompt (or speech) with [MDM](https://github.com/GuyTevet/motion-diffusion-model) and render it on a trained GauHuman avatar (mirrors the MDM → HUGS pipeline in `~/project_avatar2_hugs`).

```
Text or speech → Whisper STT → Ollama (llama3.2) prompt normalization →
MDM sampling (mdm env) → SMPL extraction (SMPLify) → coordinate conversion
(Y-up → ZJU -Z-up) → GauHuman render (gauhuman env) → mp4
```

### One-shot pipeline
```bash
./text_to_gauhuman.sh "a person jumps"                       # default avatar my_377
./text_to_gauhuman.sh "show me someone dancing"               # Ollama normalizes to "a person dancing"
./text_to_gauhuman.sh speech.wav                              # audio file → Whisper STT
./text_to_gauhuman.sh "a person dances" my_386 ./out --orbit  # orbiting camera
```
Speech flags (forwarded to `run_text2gauhuman.py`): `--speech-input` (local mic),
`--browser-input` (record from a remote browser), `--whisper-model small`,
`--refine-prompt` (extra Ollama rewrite pass), `--no-normalize` (raw prompt straight to MDM).
Or call the orchestrator directly (supports multiple avatars per run):
```bash
python scripts/run_text2gauhuman.py \
    --prompt "a person walks in a circle" \
    --subject my_377 my_386 my_392 \
    --out_root ./output_text2gauhuman
```
Outputs land in `<out_root>/<timestamp>_<prompt>/final/<subject>/result.mp4`,
with per-stage logs, `run_record.json` and benchmark timing in the run directory.

### Animate with an existing motion npz
`anim.py` renders any SMPL motion npz (`global_orient`, `body_pose`, `transl`, `betas` —
the format produced by MDM's `sample/extract_smpl_params.py`) on a trained avatar:
```bash
python anim.py \
    -m output/zju_mocap_refine/my_377_100_pose_correction_lbs_offset_split_clone_merge_prune \
    --motion_path /path/to/mdm_smpl.npz --iteration 1200 --center
```
Useful flags: `--rx/--ry/--rz` world rotation (default `-90/0/90` converts MDM's Y-up world
to ZJU's -Z-up and faces the camera), `--tx/--ty/--tz` placement offsets, `--ground Z`
floor snap, `--camera novel|train`, `--orbit`, `--white_background`, `--fps` (MDM is 20 fps).

## :love_you_gesture: Citation
<!-- --- -->

If you find the codes of this work or the associated ReSynth dataset helpful to your research, please consider citing:

```bibtex
@article{hu2023gauhuman,
  title={GauHuman: Articulated Gaussian Splatting from Monocular Human Videos},
  author={Hu, Shoukang and Liu, Ziwei},
  journal={arXiv preprint arXiv:},
  year={2023}
}
```

## :newspaper_roll: License

Distributed under the S-Lab License. See `LICENSE` for more information.

## :raised_hands: Acknowledgements

This project is built on source codes shared by [Gaussian-Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [HumanNeRF](https://github.com/chungyiweng/humannerf) and [Animatable NeRF](https://github.com/zju3dv/animatable_nerf).
