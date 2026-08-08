<div align="center">
  <img src="assets/logo.png" alt="ReCamDriving Logo" style="height: 120px; margin-bottom: 5px;" />
  <h1 style="border-bottom: none;">ReCamDriving: LiDAR-Free Camera-Controlled Video Synthesis for Novel Trajectories</h1>
</div>

<div align="center">
  <p>
    <a href="https://iron-lyk.github.io/" target="_blank">Yaokun Li</a><sup>1</sup>,
    <a href="https://github.com/Iron-LYK/ReCamDriving" target="_blank">Shuaixian Wang</a><sup>1,3</sup>,
    <a href="https://scholar.google.com/citations?user=0_LPgUYAAAAJ&hl=zh-CN" target="_blank">Mantang Guo</a><sup>2</sup>,
    <a href="https://jackailab.github.io/" target="_blank">Jiehui Huang</a><sup>4</sup>,
    <a href="https://openreview.net/profile?id=~Taojun_Ding1" target="_blank">Taojun Ding</a><sup>2</sup>
    <br>
    <a href="https://scholar.google.com.hk/citations?user=Zac1-owAAAAJ&hl=zh-TW" target="_blank">Mu Hu</a><sup>4</sup>,
    <a href="https://scholar.google.com/citations?user=mSyd3BcAAAAJ&hl=zh-CN" target="_blank">Kaixuan Wang</a><sup>2</sup>,
    <a href="https://scholar.google.com/citations?user=u8Q0_xsAAAAJ&hl=zh-CN" target="_blank">Shaojie Shen</a><sup>4</sup>,
    <a href="https://ise.sysu.edu.cn/teacher/TanGuang" target="_blank">Guang Tan</a><sup>1</sup>
  </p>
  <p>
    <sup>1</sup> Sun Yat-sen University &nbsp;&nbsp;
    <sup>2</sup> ZYT &nbsp;&nbsp;
    <sup>3</sup> Shenzhen Polytechnic University &nbsp;&nbsp;
    <br>
    <sup>4</sup> The Hong Kong University of Science and Technology
  </p>
</div>

<p align="center">
  <a href='https://recamdriving.github.io/'><img src='https://img.shields.io/badge/Project-Page-Green'></a>
  &nbsp;
  <a href="https://arxiv.org/abs/2512.03621"><img src="https://img.shields.io/static/v1?label=Arxiv&message=ReCamDriving&color=red&logo=arxiv"></a>
</p>

ReCamDriving is a LiDAR-free, camera-controlled video synthesis framework for generating driving
videos along novel lateral trajectories. Given a source video, the target camera displacement,
and an aligned 3D Gaussian Splatting (3DGS) rendering from the laterally shifted target
trajectory, it produces target-view videos with consistent spatial structure and temporal
dynamics.

<div align="center">
<br>
  <img width="80%" src="assets/teaser.png" alt="ReCamDriving Teaser Image: Comparison of novel-trajectory generation methods">
<br>
</div>

## Installation

Create the tested Python 3.10 environment and install the current source checkout:

```bash
git clone https://github.com/Iron-LYK/ReCamDriving.git
cd ReCamDriving
conda env create -f environment.yml
conda activate recamdriving
python -m pip install -e .
```

Run the commands below from the repository root.

## Model Preparation

Download the
[ReCamDriving checkpoint](https://huggingface.co/Iron-lyk/ReCamDriving/resolve/main/ReCamDriving.ckpt)
and place it at:

```text
checkpoints/ReCamDriving.ckpt
```

ReCamDriving also requires `Wan2.1_VAE.pth` from
[Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/main). Download the file and
place it at:

```text
checkpoints/Wan2.1_VAE.pth
```

The commands below pass this local path explicitly. Alternatively, if `--wan-vae` is omitted,
inference downloads the pinned VAE revision to the Hugging Face cache, normally
`~/.cache/huggingface/hub`, rather than to `checkpoints/`. The cache location can be changed with
`HF_HOME` or `HF_HUB_CACHE`.

## Inference

Each inference run requires three inputs: a clean `source_video` from the original trajectory, a
`condition_video` rendered from the reconstructed 3DGS along a laterally shifted target
trajectory, and the signed displacement passed through `--lateral-offset-m`. The code constructs
the corresponding relative camera pose automatically. Positive offsets move the camera right;
negative offsets move it left.

The source and condition videos must cover the same time interval. The condition video is
typically rendered from a 3DGS reconstruction of the scene depicted in the source video. Although
our work focuses on driving scenes, the method is not inherently limited to autonomous driving
and may also be applied to general scenes. ReCamDriving is also independent of the 3DGS
reconstruction approach: both per-scene optimization and feed-forward reconstruction can provide
the condition video.

For quick evaluation, this repository includes four per-scene optimized examples in
`examples/scene_1` through `examples/scene_4`, and four feed-forward examples in
`examples/gaussianstorm/scene_1` through `examples/gaussianstorm/scene_4`.

### Conditions from Per-Scene Optimized 3DGS

DriveStudio is used as the representative per-scene optimization pipeline. The provided
conditions were rendered after optimizing a separate 3DGS model for each driving scene.

```bash
CUDA_VISIBLE_DEVICES=0 python infer \
  --source-video examples/scene_1/source.mp4 \
  --condition-video examples/scene_1/condition_left_3m.mp4 \
  --lateral-offset-m -3 \
  --checkpoint checkpoints/ReCamDriving.ckpt \
  --wan-vae checkpoints/Wan2.1_VAE.pth \
  --output outputs/drivestudio_scene_1_left_3m.mp4 \
  --seed 0 \
  --steps 50 \
  --device cuda:0
```

See the original [DriveStudio repository](https://github.com/ziyc/drivestudio) for its scene
reconstruction pipeline. Detailed scripts for rendering shifted trajectories with DriveStudio
and constructing the ParaDrive training dataset will be released separately.

### Conditions from Feed-Forward 3DGS Reconstruction

[GaussianSTORM](https://github.com/NVlabs/GaussianSTORM) is used as the representative
feed-forward reconstruction pipeline. It predicts scene Gaussians from image context and renders
the requested target views without per-scene optimization.

```bash
CUDA_VISIBLE_DEVICES=0 python infer \
  --source-video examples/gaussianstorm/scene_2/source.mp4 \
  --condition-video examples/gaussianstorm/scene_2/condition_right_3m.mp4 \
  --lateral-offset-m 3 \
  --checkpoint checkpoints/ReCamDriving.ckpt \
  --wan-vae checkpoints/Wan2.1_VAE.pth \
  --output outputs/gaussianstorm_scene_2_right_3m.mp4 \
  --seed 0 \
  --steps 50 \
  --device cuda:0
```

The separate
[GaussianSTORM-ReCamDriving companion repository](https://github.com/Iron-LYK/GaussianSTORM-ReCamDriving)
provides the complete setup, example and custom Waymo data preparation, and lateral-view rendering. Follow its
README for the tested environment, data, and rendering instructions.

## Acknowledgements And License

ReCamDriving builds on [ReCamMaster](https://github.com/KlingAIResearch/ReCamMaster),
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), and
[Wan2.1](https://github.com/Wan-Video/Wan2.1). Original ReCamDriving code is MIT-licensed, while
bundled DiffSynth-derived code remains under Apache-2.0. See [LICENSE](LICENSE) for the applicable
terms and third-party attributions.

## 🔗 Citation

If you find our work helpful, please consider citing:

```bibtex
@misc{li2025recamdrivinglidarfreecameracontrollednovel,
      title={ReCamDriving: LiDAR-Free Camera-Controlled Video Synthesis for Novel Trajectories},
      author={Yaokun Li and Shuaixian Wang and Mantang Guo and Jiehui Huang and Taojun Ding and Mu Hu and Kaixuan Wang and Shaojie Shen and Guang Tan},
      year={2025},
      eprint={2512.03621},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2512.03621},
}
```
