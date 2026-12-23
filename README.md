# TransRec

Initial research code for **“TransRec: Learning Transferable Recommendation from Mixture-of-Modality Feedback”**.

TransRec studies transferable recommendation from sequences whose items may come from different modalities. Instead of representing users and items only through platform-specific IDs, the model encodes item content directly and learns user representations from ordered interactions. The implementation in this repository focuses on text and visual items, using BERT and ResNet-18 as item encoders and Transformer blocks as the sequential user encoder.

## Method overview

In the mixture-of-modality (MoM) setting used by the paper, each individual item has one content modality, while a user's interaction sequence may contain items from multiple modalities.

The implemented pipeline contains three main parts:

1. **Item encoders** convert text and image content into a shared representation space. Text items use a BERT-based encoder followed by attention and projection; visual items use ResNet-18 followed by projection.

2. **User encoder** applies Transformer layers to the ordered sequence of item representations, with positional embeddings and optional modality embeddings.

3. **Recommendation objective** scores candidate items with inner products between user and item representations. The training code supports binary cross-entropy or a pairwise objective.

## Requirements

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

Training and evaluation require CUDA and Horovod with PyTorch support.

### Pretrained TransRec weights

Download [TransRec-weights.pt](https://drive.google.com/file/d/1BtiJg6-0RL18WpEafI1VRIm5SBvecBlh/view?usp=drive_open) from Google Drive.

