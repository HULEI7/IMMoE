<h3 align="center"><a href="">🔥🔥 IMMoE: Incomplete Multi-View Anomaly Detection via Mixture of View Experts Fusion</a></h3>
<div align="center">
  <a href="https://arxiv.org/abs/2607.19032"><img src="https://img.shields.io/badge/Arxiv-2607.19032-red"></a>
</div>
<br>

## 📅 News
- **[2026.08.16]** We release the code.
- **[2026.07.21]** We release the [arXiv paper](https://arxiv.org/abs/2607.19032).
- **[2026.06.18]** 🎉🎉🎉 Our IMMoE is accepted by ECCV 2026.


## 🔨 Requirement
```bash
conda create -n IMMoE python==3.8.12
conda activate IMMoE
pip install -r requirements.txt
```

## 🐳 Data

| Datasets | <img src="https://huggingface.co/front/assets/huggingface_logo-noborder.svg" alt="🤗" width="20"/> Hugging Face |
|:------:|:--------:|
| RIMAD | [eehulei/RIMAD](https://huggingface.co/datasets/eehulei/RIMAD)  | 


## 🚀 Run Experiments

### Training
```bash
python train.py
```

### Visualization

```bash
python vis.py
```

## Citation
If you find our work inspiring or use our codebase in your research, please cite our work:
```
@inproceedings{hu2026immoe,
  title={IMMoE: Incomplete Multi-View Anomaly Detection via Mixture of View Experts Fusion},
  author={Hu, Lei},
  booktitle={European Conference on Computer Vision},
  pages={40--57},
  year={2026},
  organization={Springer}
}
```

## ❤️ Acknowledgements

Our work is based on [Real-IAD](https://realiad4ad.github.io/Real-IAD/), [Dinomaly](https://github.com/guojiajeremy/Dinomaly) and [INP-Former](https://github.com/luow23/INP-Former). Thank them for their excellent work.
