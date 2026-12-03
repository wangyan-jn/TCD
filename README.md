# Temporal Causal Decomposition (TCD)

**This paper has been accepted to AAAI 2027.**

[Temporal Order as Causal Sequential Mappings: Counterfactual Reasoning over Trajectory Graph for Video Classification](https://openreview.net/forum?id=RyI1ioFhVp)  
Yan Wang, Lei Meng, Zhuang Qi, Junjun Gu, Guoqing Chao, and Xiangxu Meng.

## Results

| Dataset | Videos | Acc@1 | Acc@5 | Checkpoint |
| --- | ---: | ---: | ---: | --- |
| MSR-VTT | 2,990 | 63.14 | 88.73 | [msrvtt.pt](https://github.com/wangyan-jn/TCD/releases/download/v1.0/msrvtt.pt) |
| ActivityNet | 4,915 | 92.59 | 98.80 | [activitynet.pt](https://github.com/wangyan-jn/TCD/releases/download/v1.0/activitynet.pt) |
| Something-Something | 27,157 | 71.08 | 93.80 | [ssv2.pt](https://github.com/wangyan-jn/TCD/releases/download/v1.0/ssv2.pt) |

## Prepare data

[MSR-VTT](https://www.microsoft.com/en-us/research/publication/msr-vtt-a-large-video-description-dataset-for-bridging-video-and-language/) · [ActivityNet](http://activity-net.org/) · [Something-Something](https://www.qualcomm.com/developer/software/something-something-v-2-dataset)

`evaluation/tracks/` contains the object trajectories used for evaluation, stored as bounding boxes across eight sampled frames per video.

## Inference

Use Python 3.10 and install the dependencies with `pip install -r evaluation/requirements.txt`. For Something-Something, also install `flash-attn==2.5.2`.

Download a checkpoint from the table into `checkpoints/` and place its dataset in `data/<dataset>/`. Run the matching command to print Acc@1 and Acc@5.

```bash
python evaluate.py --dataset msrvtt
python evaluate.py --dataset activitynet
python evaluate.py --dataset ssv2
```

See `python evaluate.py --help` for the expected input files.
