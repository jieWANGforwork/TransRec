# TransRec

[![Paper](https://img.shields.io/badge/paper-APWeb--WAIM%202024-4c78a8.svg)](https://doi.org/10.1007/978-981-97-7235-3_13)
[![arXiv](https://img.shields.io/badge/arXiv-2206.06190-b31b1b.svg)](https://arxiv.org/abs/2206.06190)

Initial research code for **“TransRec: Learning Transferable Recommendation from Mixture-of-Modality Feedback”**, published at APWeb-WAIM 2024.

TransRec studies transferable recommendation from sequences whose items may come from different modalities. Instead of representing users and items only through platform-specific IDs, the model encodes item content directly and learns user representations from ordered interactions. The implementation in this repository focuses on text and visual items, using BERT and ResNet-18 as item encoders and Transformer blocks as the sequential user encoder.

> [!IMPORTANT]
> This repository is an **initial research snapshot**, not a ready-to-run package. The datasets and original environment specification are not included. [Pretrained model weights](#pretrained-transrec-weights) are available through Google Drive. The current scripts also contain machine-specific paths, placeholder values, and unresolved naming/configuration inconsistencies. Complete the [reproduction checklist](#reproduction-checklist) before attempting to train or evaluate the model.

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
| [`run.py`](run.py) | Original training entry point and checkpoint writer. |
| [`test.py`](test.py) | Original full-catalog evaluation entry point. |
| [`model.py`](model.py) | Text, visual, item, and user encoders and the `TransRec` model. |
| [`dataloader.py`](dataloader.py) | Training dataset, negative sampling, and batch collation. |
| [`data_test.py`](data_test.py) | Evaluation datasets and batch collation. |
| [`preprocess.py`](preprocess.py) | Article parsing and BERT tokenization helpers. |
| [`parameters.py`](parameters.py) | Command-line argument definitions available in this snapshot. |
| [`paras.py`](paras.py) | Image preprocessing and the selected BERT/ResNet fine-tuning parameter sets. |
| [`metrics_whole_torch.py`](metrics_whole_torch.py) | Ranking metrics, including HR, nDCG, AUC, MRR, and recall helpers. |
| [`bert.py`](bert.py), [`layer.py`](layer.py) | BERT and Transformer components derived from upstream implementations. |
| [`resnet.py`](resnet.py) | ResNet-18 implementation derived from torchvision. |
| [`utils.py`](utils.py) | Logging, checkpoint, Horovod, and metric utilities. |

## Requirements

The original Python and package versions were not recorded, so exact version pins cannot be recovered from this repository. The source imports the following external packages:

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

The training and evaluation code was written for a CUDA-enabled, multi-GPU Horovod environment. Several code paths call CUDA or Horovod unconditionally, so CPU-only or non-Horovod execution is not supported without source changes. Install mutually compatible PyTorch, CUDA, and Horovod versions for your system; no environment lockfile or verified one-line installation command is available here.

## Data and pretrained models

The [pretrained checkpoint](#pretrained-transrec-weights) supplies the learned model weights. See [MoM dataset access](#mom-dataset-access) to request the data. The table below lists the artifacts used by the training and evaluation scripts.

| Artifact | Expected use in the current code |
| --- | --- |
| Text encoder files | A BERT-compatible tokenizer and configuration directory; the original scripts point to local Chinese BERT assets. The custom `BertModel` is constructed from configuration, so restore the intended learned weights through an adapted model-checkpoint flow. |
| Visual encoder weights | A ResNet-18 state dictionary; `run.py` points to an ImageNet-pretrained checkpoint stored outside the repository. |
| Text item catalog | `preprocess.py` reads whitespace-delimited records whose first two fields are interpreted as item ID and title. Adapt the parser if titles can contain whitespace or if additional fields are required. |
| Interaction sequences | NumPy arrays loaded with `allow_pickle=True`; each record is treated as a chronological sequence of item IDs. In the current loaders, string IDs beginning with `2` are treated as text items and the remainder as visual items. |
| Visual item array and IDs | Image tensors/arrays and their item-ID mapping. Inputs must ultimately match the ResNet-18 image format; `paras.py` defines resize, crop, and ImageNet normalization transforms. |
| Candidate item IDs | An item list used for negative sampling and full-catalog evaluation. |
| Evaluation masks | Per-user full-catalog masks used to exclude observed items during ranking; the current evaluation loader also references a local negative-sample array. |
| Model checkpoint | The [pretrained weights](#pretrained-transrec-weights) contain `model_state_dict`. Resuming a training run also requires its optimizer state. |

Only load trusted NumPy files when `allow_pickle=True` is enabled. The exact original schemas and file locations are not documented in this snapshot, and the paper's source-domain data may be subject to privacy or copyright restrictions.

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

Strict loading, article ranking on local samples, and mixed text and image inference were verified with this export.

### MoM dataset access

Submit the [MoM dataset access request form](https://docs.google.com/forms/d/e/1FAIpQLSeQnlYQu7M9OmKjFwge0Tvi84H-PmjdpMqMVqZz8KmJ6Sb_Lw/viewform) with your contact email, name, affiliation, and intended research use. A TransRec author reviews requests and follows up by email with access information.

### Reference experiment context

The paper reports a private QQBrowser source dataset with article-title and video-thumbnail items, followed by transfer experiments on TN-mixed, TN-video, TN-text, and DouYin target datasets. These processed datasets and their split files are not included here.

For the reported source-domain setup, the paper specifies Adam with a learning rate of `1e-4`, 256-dimensional item representations, a batch size of 512, four user-encoder layers, four attention heads, `3 x 224 x 224` images, and a maximum text length of 32. Training used four NVIDIA A100 GPUs with 40 GB of memory each. Treat these as paper-level reference settings rather than defaults verified against this code snapshot: for example, `run.py` currently hard-codes a batch size of 128.

## Reproduction checklist

The unmodified checkout is expected to fail before training. At minimum, resolve the following items for your environment:

1. **Replace paths and placeholders.** Update the absolute paths and `xxx`/`XXX` placeholders in `run.py`, `test.py`, `dataloader.py`, `data_test.py`, `preprocess.py`, and `parameters.py` with your own artifact locations.
2. **Align the argument schema.** The model and loaders reference arguments that are absent from `parameters.py`, including `article_attributes`, `use_adapter`, `use_pretrain_news_encoder`, `pretrain_news_encoder_path`, `use_pretrained`, `load_ckpt_name`, and `max_steps_per_epoch`. `preprocess.py` expects `article_attributes`, while the parser currently defines `news_attributes`.
3. **Reconcile dataset class names.** `run.py` imports `TransRecTorchDataset` but instantiates `MFlowTorchDataset`; `dataloader.py` also references `MFlowTorchDataset` in `super(...)`. `test.py` imports capitalized dataset classes but instantiates lower-case or `MFlowTorchDataset` names, and some evaluation dataset constructors make the same lower-case references.
4. **Restore the missing evaluation configuration.** `data_test.py` imports `parameters_m2m_nsp`, which is not included in the repository.
5. **Use one visual-feature key.** The training collator emits `videos_item`, while `run.py` and `model.py` expect `vis_item`.
6. **Repair preprocessing syntax and fields.** `preprocess.py` currently ends with an incomplete line continuation and does not compile. It also imports `word_tokenize`, which is absent from `utils.py`, and its abstract/body branches require fields that are not assigned by the parser as written.
7. **Configure execution explicitly.** Replace the hard-coded `CUDA_VISIBLE_DEVICES`, decide the intended Horovod world size, and ensure rank-dependent code is consistent with that choice.
8. **Record a reproducible experiment configuration.** Fix random seeds, dependency versions, dataset splits, checkpoint selection, and output paths before reporting results.

Because these changes depend on the private artifact layout and the intended experiment, this README does not advertise a generic training command. After completing the checklist, use `run.py` as the training entry point and `test.py` as the evaluation entry point through the Horovod launcher configured for your environment.

## Evaluation

`test.py` performs full-catalog inner-product scoring and reports:

- Hit Rate at 5 and 10 (`HR@5`, `HR@10`)
- normalized Discounted Cumulative Gain at 5 and 10 (`nDCG@5`, `nDCG@10`)

Additional metric helpers are available in `metrics_whole_torch.py`. The [pretrained checkpoint](#pretrained-transrec-weights) supports model loading and inference. Reproducing the paper's reported numbers requires the corresponding processed evaluation split and experiment settings.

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

## Third-party code and license status

`bert.py` and `layer.py` retain notices for code derived from the Google AI Language and Hugging Face implementations under the Apache License 2.0. `resnet.py` identifies the corresponding torchvision implementation as its source.

There is currently **no repository-wide license file**. Do not assume that the repository as a whole is licensed for reuse, modification, or redistribution; the notices embedded in individual files continue to apply. For permission questions, contact the maintainer.

## Questions

For questions about the released code, please open a GitHub issue. For questions
about the method or experiments, refer to the corresponding paper and its author
contact information.
