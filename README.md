# DDPM on histopathology images

A denoising diffusion probabilistic model (Ho et al., 2020), implemented from scratch in PyTorch and trained on
the Histopathology collection (5179 images) of the Kaggle dataset
[rushilprajapati/data-final](https://www.kaggle.com/datasets/rushilprajapati/data-final). ECE 285 homework 3.

```sh
pip install -r requirements.txt
python prepare_data.py              # downloads the dataset into data/Histopathology
python train.py --run base          # 64x64, 100k steps, resumable
python evaluate.py --run base       # samples + Inception Score / FID (pytorch-ignite)
```

- `ddpm.py`: U-Net noise predictor and the Gaussian diffusion (training loss, DDPM and DDIM sampling)
- `train.py`: training with EMA weights; checkpoints, EMA snapshots, loss log and sample grids in `runs/<run>/`
- `evaluate.py`: Inception Score and FID with pytorch-ignite (pool3 features of the pytorch-fid Inception network)
