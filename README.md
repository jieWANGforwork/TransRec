# TransRec

[![Paper](https://img.shields.io/badge/paper-APWeb--WAIM%202024-4c78a8.svg)](https://doi.org/10.1007/978-981-97-7235-3_13)
[![arXiv](https://img.shields.io/badge/arXiv-2206.06190-b31b1b.svg)](https://arxiv.org/abs/2206.06190)

Code for **“TransRec: Learning Transferable Recommendation from Mixture-of-Modality Feedback”**, published at APWeb-WAIM 2024.

TransRec studies transferable recommendation from sequences whose items may come from different modalities. Instead of representing users and items only through platform-specific IDs, the model encodes item content directly and learns user representations from ordered interactions. The implementation in this repository focuses on text and visual items, using BERT and ResNet-18 as item encoders and Transformer blocks as the sequential user encoder.

[Download the pretrained TransRec weights](#pretrained-transrec-weights) and
see the [loading example](#pretrained-transrec-weights) below. Training and
full-catalog evaluation require separate interaction data and item features.

## Method overview

In the mixture-of-modality (MoM) setting used by the paper, each individual item has one content modality, while a user's interaction sequence may contain items from multiple modalities.

The implemented pipeline contains three main parts:

1. **Item encoders** convert text and image content into a shared representation space. Text items use a BERT-based encoder followed by attention and projection; visual items use ResNet-18 followed by projection.
2. **User encoder** applies Transformer layers to the ordered sequence of item representations, with positional embeddings and optional modality embeddings.
3. **Recommendation objective** scores candidate items with inner products between user and item representations. The training code supports binary cross-entropy or a pairwise objective.

For the complete formulation, transfer settings, and experimental results, see the [published paper](https://doi.org/10.1007/978-981-97-7235-3_13) or the [arXiv version](https://arxiv.org/abs/2206.06190).

## Repository structure

| Path | Purpose |
| --- | --- |
| [`run.py`](run.py) | Training entry point and checkpoint writer. |
| [`test.py`](test.py) | Full-catalog evaluation entry point. |
| [`model.py`](model.py) | Text, visual, item, and user encoders and the `TransRec` model. |
| [`dataloader.py`](dataloader.py) | Training dataset, negative sampling, and batch collation. |
| [`data_test.py`](data_test.py) | Evaluation datasets and batch collation. |
| [`preprocess.py`](preprocess.py) | Article parsing and BERT tokenization helpers. |
| [`parameters.py`](parameters.py) | Command-line arguments. |
| [`paras.py`](paras.py) | Image preprocessing and the selected BERT/ResNet fine-tuning parameter sets. |
| [`metrics_whole_torch.py`](metrics_whole_torch.py) | Ranking metrics, including HR, nDCG, AUC, MRR, and recall helpers. |
| [`bert.py`](bert.py), [`layer.py`](layer.py) | BERT and Transformer components derived from upstream implementations. |
| [`resnet.py`](resnet.py) | ResNet-18 implementation derived from torchvision. |
| [`utils.py`](utils.py) | Logging, checkpoint, Horovod, and metric utilities. |

## Requirements

The Python scripts use the following packages.

- Python 3
- PyTorch and torchvision
- Hugging Face Transformers
- NumPy
- TensorFlow (used by `preprocess.py` for file I/O)
- Horovod with PyTorch support
- Pillow
- LMDB
- tqdm
- six
- packaging

Training and evaluation use CUDA and Horovod. Match the PyTorch and Horovod builds to your CUDA installation.

## Data and pretrained models

The [pretrained checkpoint](#pretrained-transrec-weights) supplies the learned model weights. The table below lists the artifacts used by the training and evaluation scripts.

| Artifact | How the scripts use it |
| --- | --- |
| Text encoder files | A BERT-compatible tokenizer and configuration directory; the original scripts point to local Chinese BERT assets. The custom `BertModel` is constructed from configuration, so restore the intended learned weights through an adapted model-checkpoint flow. |
| Visual encoder weights | A ResNet-18 state dictionary; `run.py` points to an ImageNet-pretrained checkpoint stored outside the repository. |
| Text item catalog | `preprocess.py` reads whitespace-delimited records whose first two fields are interpreted as item ID and title. Adapt the parser if titles can contain whitespace or if additional fields are required. |
| Interaction sequences | NumPy arrays loaded with `allow_pickle=True`; each record is treated as a chronological sequence of item IDs. In the current loaders, string IDs beginning with `2` are treated as text items and the remainder as visual items. |
| Visual item array and IDs | Image tensors/arrays and their item-ID mapping. Inputs must ultimately match the ResNet-18 image format; `paras.py` defines resize, crop, and ImageNet normalization transforms. |
| Candidate item IDs | An item list used for negative sampling and full-catalog evaluation. |
| Evaluation masks | Per-user full-catalog masks used to exclude observed items during ranking; the current evaluation loader also references a local negative-sample array. |
| Model checkpoint | The [pretrained weights](#pretrained-transrec-weights) contain `model_state_dict`. Resuming a training run also requires its optimizer state. |

Use only trusted files when loading NumPy objects with `allow_pickle=True`.

### Pretrained TransRec weights

Download [TransRec-weights.pt](https://drive.google.com/file/d/1BtiJg6-0RL18WpEafI1VRIm5SBvecBlh/view?usp=drive_open) from Google Drive (439.4 MiB). Anyone with the link can download the file.

The PyTorch file contains the model state dictionary under `model_state_dict`. SHA-256 `ca87f8a23d5c44ef068b8590b90c9a469ef8b72d750186a562d666c9954e3c13`.

Run the example from the repository directory after downloading the file. Use a PyTorch version with `weights_only` support.

```python
from types import SimpleNamespace

import torch
from transformers import AutoConfig

from bert import BertModel
from model import TransRec
from resnet import resnet18

args = SimpleNamespace(
    mode="test", enable_gpu=False, enable_hvd=False,
    num_words_title=32, num_words_abstract=50, num_words_body=50,
    news_attributes=["title"], word_embedding_dim=768,
    num_attention_heads=4, news_query_vector_dim=200, drop_rate=0.1,
    news_dim=256, item_dim=256, use_pretrain_news_encoder=False,
    hidden_size=256, user_log_length=25, use_mask_token=False,
    use_absolute_position_embeddings=True, hidden_dropout_prob=0.1,
    use_modal_embeddings=False, user_layers=4, use_adapter=False, use_pool=False,
    bce=True, from_scratch=False, intermediate_size=128, hidden_act="gelu",
    attention_probs_dropout_prob=0.1, layer_norm_eps=1e-12, is_decoder=False,
    mim_task=True, ppratio=1, npratio=1,
)

config = AutoConfig.from_pretrained("bert-base-chinese", output_hidden_states=True)
model = TransRec(args, BertModel(config), resnet18(pretrained=False))
checkpoint = torch.load("TransRec-weights.pt", map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.eval()
```

### Experimental settings

The paper reports a private QQBrowser source dataset with article-title and video-thumbnail items, followed by transfer experiments on TN-mixed, TN-video, TN-text, and DouYin target datasets. These processed datasets and their split files are not included here.

For the reported source-domain setup, the paper specifies Adam with a learning rate of `1e-4`, 256-dimensional item representations, a batch size of 512, four user-encoder layers, four attention heads, `3 x 224 x 224` images, and a maximum text length of 32. Training used four NVIDIA A100 GPUs with 40 GB of memory each. The batch size in `run.py` is 128.

## Training and data configuration

The training entry point is [run.py](run.py). Set the dataset locations, encoder
paths, device IDs and Horovod configuration for your environment. The model
loading example above works independently of the dataset loaders.

The training and evaluation scripts require dataset-specific configuration.
For a custom dataset, align the item attributes, dataset class names and
visual feature keys across the loaders and the model. The evaluation loader
imports an external `parameters_m2m_nsp` module. The text preprocessing
script requires a tokenizer and a complete field parser for your catalog.

## Evaluation

`test.py` performs full-catalog inner-product scoring and reports:

- Hit Rate at 5 and 10 (`HR@5`, `HR@10`)
- normalized Discounted Cumulative Gain at 5 and 10 (`nDCG@5`, `nDCG@10`)

Additional metric helpers are available in `metrics_whole_torch.py`. The [pretrained checkpoint](#pretrained-transrec-weights) supports model loading and inference.

## Citation

If this work is useful in your research, please cite the published version
below. The earlier arXiv manuscript has a different author list; use the author
list associated with the version you consulted.

```bibtex
@inproceedings{wang2024transrec,
  author    = {Jie Wang and Fajie Yuan and Mingyue Cheng and Joemon M. Jose and
               Chenyun Yu and Beibei Kong and Zhijin Wang and Bo Hu and Zang Li},
  title     = {TransRec: Learning Transferable Recommendation from Mixture-of-Modality Feedback},
  booktitle = {Web and Big Data},
  series    = {Lecture Notes in Computer Science},
  volume    = {14962},
  pages     = {193--208},
  publisher = {Springer Nature Singapore},
  year      = {2024},
  doi       = {10.1007/978-981-97-7235-3_13}
}
```

## Third-party code and licensing

`bert.py` and `layer.py` retain notices for code derived from the Google AI Language and Hugging Face implementations under the Apache License 2.0. `resnet.py` identifies the corresponding torchvision implementation as its source.

The repository has no separate project-wide license file. The notices in individual files apply to their respective components. For permission questions, contact the maintainer.

## Questions

For questions about the released code, please open a GitHub issue. For questions
about the method or experiments, refer to the corresponding paper and its author
contact information.
