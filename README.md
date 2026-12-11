# Image-to-Image Translation Framework Embedded with Rotation Symmetry Priors (TPAMI 2026)

Feiyu Tan, Heran Yang, Qihong Duan, Kai Ye, Qi Xie, and Deyu Meng

[📄 Paper (arXiv)](https://arxiv.org/abs/2604.12805) · [📎 Supplementary material (PDF)](Supplementary.pdf) · [📦 Pretrained models](https://github.com/tanfy929/Equivariant-I2I/releases/tag/tpami-2026)

## 💡 Motivation

![Two patches on a cup rim viewed at an angle, before and after a change of coordinates.](https://raw.githubusercontent.com/tanfy929/ImageFolder/452febd7338e17c4bac29572ce1e96e07c08dddb/Equivariant-I2I/cup_xq.png)

As shown on the left side of the figure above, two image patches extracted from the rim of the cup clearly exhibit correlated structures. However, due to the shooting perspective, differences in curvature and thickness arise between them, making it impossible to characterize their symmetry through simple rotation transformations.

As shown on the right side of the figure above, adopting proper affine operations (rotation and scaling) can well restore the strict rotation symmetry between the image patches. Building upon this insight, we propose a transformation-learnable equivariant convolution (TL-Conv) to preserve structural symmetry priors under an adaptively learned transformation group.

## Method

The **EQ** models use rotation-equivariant convolutions. The **TLEQ** models learn the orientation and axis scales of a coordinate change together with the filter coefficients. For a rotation group $S$ and a learned coordinate change $D_w$, the resulting group is $S_w = D_w S D_w^{-1}$. The [TL-Conv implementation](Unpaired_I2I/TLEQ-CycleGAN/models/F_Conv.py) constructs the filters used in the [CycleGAN generator](Unpaired_I2I/TLEQ-CycleGAN/models/networks.py).

![Image-to-image translation framework with transformation-learnable equivariant convolutions.](https://raw.githubusercontent.com/tanfy929/ImageFolder/452febd7338e17c4bac29572ce1e96e07c08dddb/Equivariant-I2I/TLEQ-I2I.png)

## 🚀 Getting started

The experiments used Python 3.10.11, PyTorch 2.0.0 and CUDA 11.8. To create the Linux Conda environment, run the following commands from the repository root.

```bash
conda env create -f torch2.0.yaml
conda activate torch2.0
```

### Unpaired image-to-image translation

| Backbone | CNN | Fixed rotation group | Learnable transformation group | Original training and testing instructions |
| --- | --- | --- | --- | --- |
| CycleGAN | [CycleGAN](Unpaired_I2I/CycleGAN) | [EQ-CycleGAN](Unpaired_I2I/EQ-CycleGAN) | [TLEQ-CycleGAN](Unpaired_I2I/TLEQ-CycleGAN) | [CycleGAN](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) |
| CUT | [CUT](Unpaired_I2I/CUT) | [EQ-CUT](Unpaired_I2I/EQ-CUT) | [TLEQ-CUT](Unpaired_I2I/TLEQ-CUT) | [CUT](https://github.com/taesungp/contrastive-unpaired-translation) |
| santa | [santa](Unpaired_I2I/santa) | [EQ-santa](Unpaired_I2I/EQ-santa) | [TLEQ-santa](Unpaired_I2I/TLEQ-santa) | [santa](https://github.com/Mid-Push/santa) |

### 📦 Pretrained models and datasets

Each natural-image archive contains four generator files for three models. TLEQ-CycleGAN uses `latest_net_G_A.pth` and `latest_net_G_B.pth`. TLEQ-CUT and TLEQ-santa each use a separate `latest_net_G.pth`. The files are already arranged by task and model for the test scripts.

| Task | Direction for the reported translation | Dataset | Download |
| --- | --- | --- | --- |
| Yosemite | Winter → summer (`BtoA`) | [CycleGAN datasets](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/docs/datasets.md) | [summer2winter.zip](https://github.com/tanfy929/Equivariant-I2I/releases/download/tpami-2026/summer2winter.zip) |
| Face age translation | Old → young (`BtoA`) | [santa's old2young split](https://github.com/Mid-Push/santa#dataset) | [young2old.zip](https://github.com/tanfy929/Equivariant-I2I/releases/download/tpami-2026/young2old.zip) |
| BDD100K | Day → night (`AtoB`) | [BDD100K](https://github.com/bdd100k/bdd100k) | [day2night.zip](https://github.com/tanfy929/Equivariant-I2I/releases/download/tpami-2026/day2night.zip) |
| Multi-contrast MRI | Cross-contrast translation | [BraTS 2019](https://www.med.upenn.edu/cbica/brats2019.html) | [mri-translation.zip](https://github.com/tanfy929/Equivariant-I2I/releases/download/tpami-2026/mri-translation.zip) |

The [CycleGAN dataset guide](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/docs/datasets.md) also covers `iphone2dslr_flower`. Prepare the natural-image data with `trainA/`, `trainB/`, `testA/` and `testB/` under one dataset directory. For the domain ordering used above, A/B are summer/winter, young/old, and day/night respectively.

### Run a pretrained generator

For example, download `summer2winter.zip` from the table above and run the following from the repository root. Set `DATA` to the extracted Yosemite dataset. The same weights directory can be used for all three backbones.

```bash
DATA=/absolute/path/to/summer2winter_yosemite
unzip summer2winter.zip -d checkpoints
CKPT="$PWD/checkpoints/summer2winter"

cd Unpaired_I2I/TLEQ-CycleGAN
python test.py --model cycle_gan --name TLEQ-CycleGAN --dataroot "$DATA" --direction BtoA --checkpoints_dir "$CKPT" --epoch latest --gpu_ids 0 --eval

cd ../TLEQ-CUT
python test.py --model cut --name TLEQ-CUT --dataroot "$DATA" --direction BtoA --checkpoints_dir "$CKPT" --epoch latest --gpu_ids 0 --eval

cd ../TLEQ-santa
python test.py --model santa --name TLEQ-santa --dataroot "$DATA" --direction BtoA --checkpoints_dir "$CKPT" --epoch latest --gpu_ids 0 --eval
```

Each script writes an HTML gallery and translated images under its own `results/` directory. For training, run `train.py` from the chosen model directory and pass the dataset path and direction explicitly. For example, from `Unpaired_I2I/TLEQ-CycleGAN`:

```bash
python train.py --model cycle_gan --name winter2summer_train --dataroot "$DATA" --direction BtoA --gpu_ids 0 --display_id -1
```

### Multi-contrast MRI translation

From the repository root, run `unzip mri-translation.zip -d MRI_translation`. This places the three checkpoints in the locations used by the corresponding `Run_EGC.py` test routines.

| Model implementation | Checkpoint in its `checkpoint/` directory |
| --- | --- |
| [HyperGAN](MRI_translation/HyperGAN) | `EDgan_state_170.pth` |
| [EQ-HyperGAN](MRI_translation/EQ-HyperGAN) | `EDgan_state_192.pth` |
| [TLEQ-HyperGAN (bicubic basis)](MRI_translation/TLEQ-HyperGAN-bicubic) | `EDgan_state_179.pth` |

The [Fourier implementation](MRI_translation/TLEQ-HyperGAN) uses the separate `EDgan_state_181.pth` checkpoint included in that directory. For evaluation on BraTS 2019, the test routines expect preprocessed volumes and `dataInfo.txt` under `MRI_translation/BraTS_new/`.

### Image restoration

The [restoration experiments](Image_Restoration) cover single-image deraining, denoising and ×2 super-resolution. Run each pair of commands from the indicated directory, adjusting the device index and dataset paths for your machine.

**Deraining** · [Image_Restoration/DeRain/TLEQ/src](Image_Restoration/DeRain/TLEQ/src)

```bash
# Train
python main.py --model newfconv_rcdnet --save RCDNet_syn_newfconv --scale 2 --epochs 100 --batch_size 16 --patch_size 64 --n_threads 0 --stage 17 --lr_decay 25 --gamma 0.2 --num_M 32 --num_Z 32 --data_range 1-200/1-100 --loss 1*MSE --device 0
# Test
python main.py --data_test RainHeavyTest --ext img --scale 2 --data_range 1-200/1-100 --pre_train ../experiment/RCDNet_syn_newfconv/model/model_best.pt --model newfconv_rcdnet --test_only --save_results --save RCDNet_syn_newfconv --device 0
```

**Denoising** · [Image_Restoration/Denoising/TLEQ/src](Image_Restoration/Denoising/TLEQ/src)

```bash
# Train
python main.py --model edsr_newbconv --scale 1 --save edsr_newbconv --n_resblocks 16 --n_feats 32 --res_scale 0.1 --epochs 150 --decay 100 --patch_size 48 --lr 0.00013 --device 0
# Test
python main_test.py --model edsr_newbconv --scale 1 --pre_train ../experiment/edsr_newbconv/model/model_best.pt --save ../experiment/edsr_newbconv/ --kernel_size 5 --n_resblocks 16 --n_feats 32 --res_scale 0.1 --device 0
```

**Super-resolution** · [Image_Restoration/SR/TLEQ/src](Image_Restoration/SR/TLEQ/src)

```bash
# Train
python main_train.py --model edsr_newbconv --scale 2 --save edsr_fcnn_retrain_valid --n_resblocks 16 --n_feats 32 --res_scale 0.1 --epochs 150 --decay 100 --patch_size 96 --kernel_size 5 --tranNum 8 --device 0
# Test
python main.py --model edsr_newbconv --scale 2 --pre_train ../experiment/edsr_fcnn_retrain_valid/model/model_best.pt --save ../experiment/edsr_fcnn_retrain_valid/ --n_resblocks 16 --n_feats 32 --res_scale 0.1 --kernel_size 5 --tranNum 8 --test_only True --device 0
```

## 🔖 Citation

If you use this work, please cite our paper.

```bibtex
@article{tan2026equivarianti2i,
  title   = {Image-to-Image Translation Framework Embedded with Rotation Symmetry Priors},
  author  = {Tan, Feiyu and Yang, Heran and Duan, Qihong and Ye, Kai and Xie, Qi and Meng, Deyu},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026},
  url     = {https://arxiv.org/abs/2604.12805}
}
```

## Acknowledgments and contact

We thank the authors of CycleGAN, CUT and santa for sharing their implementations. Their repositories are linked in the backbone table above, and their license notices are included [here](Unpaired_I2I/licenses).

We will continue to update and refine the code and usage instructions. If you have any questions or would like to discuss the work, please feel free to [open an issue](https://github.com/tanfy929/Equivariant-I2I/issues) or [contact us by email](mailto:tanfy929@stu.xjtu.edu.cn).
