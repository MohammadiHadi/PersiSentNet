# PersiSentNet

**Persian/Dari sentiment classification using a Bidirectional GRU–CNN architecture.**

PersiSentNet combines pretrained Persian subword embeddings with recurrent and convolutional neural networks for binary sentiment classification in Persian-language text.

This repository provides a TensorFlow/Keras implementation of the architecture described in:

> Marjan Kamyab, Guohua Liu, Mohammad Hadi Mohammadi, and Jawad Tawhidi. *Enhancing Sentiment Knowledge in Persian/Dari Language through Bidirectional GRU-CNN Model.* CECCT 2023, ACM, pp. 119–125. [DOI: 10.1145/3637494.3637515](https://doi.org/10.1145/3637494.3637515).

## Experimental results

The PersiSentNet study reports the following results:

| Benchmark | Classification accuracy | ROC-AUC |
|---|---:|---:|
| ParsTweet | 89.72% | 95.36% |
| Digikala | 98.09% | 99.39% |

The reported performance figures are from the publication (Table 4 and ROC figures). Experimental results on different dataset may vary depending on the dataset, preprocessing, data partitioning, and training configuration.

The original experimental dataset is not distributed with this repository. Researchers interested in obtaining the original dataset may contact its authors.

## Architecture

```mermaid
flowchart TD
    A["Persian / Dari text"] --> B["Normalization and BPEmb tokenization"]
    B --> C["Pretrained subword embedding · 200k × 100"]
    C --> D["Gaussian noise and dropout"]
    D --> E["Bidirectional GRU"]
    E --> F["Optional second BiGRU"]
    F --> G["Conv1D + masked normalization"]
    G --> H["Local max pooling"]
    H --> I["Conv1D + masked normalization"]
    I --> J["Global max pooling"]
    J --> K["Dense layer · 128 units"]
    K --> L["Sigmoid · positive probability"]
```

- Hash-verified Persian BPEmb and SentencePiece tokenizer.
- Padding-aware recurrent and convolutional layers.
- Figure-aligned and prose-aligned BiGRU variants, with configurable embedding trainability.
- First-60-word or first-60-subword preprocessing; the word-based configuration uses an explicit 256-subword cap.
- Optional training-only minority oversampling.
- Separate training, validation and evaluation; checkpoints selected using validation loss.

These configurable defaults are implementation choices.

## Installation

Use a dedicated Python environment. The training stack is TensorFlow 2.16.2 and Keras 3.3.3; the CPU and CUDA profiles target Python 3.12 on supported Linux systems. Apple Silicon Metal uses Python 3.11 and the pinned Metal plugin.

**Linux CPU**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
```

**Apple Silicon Metal**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-metal.txt
```

**NVIDIA CUDA (Linux / compatible Colab GPU runtime)**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cuda.txt
```

Run commands from the repository root. The GPU option requires a detectable GPU and does not silently switch to CPU when none is detected. Platform-specific installation may require appropriate drivers and a compatible runtime.

## Dataset access and setup

See [data/README.md](data/README.md) for CSV schema, partition guidance and third-party data rights.

Obtain Persian BPEmb assets directly from the upstream provider:
```bash
python -m persisent.bpemb_assets --validate-tokenizer
```

No dataset, third-party embedding files or trained weights are distributed.

## Training

Prepare separate, authorized training and validation CSVs with the columns `Comment` (UTF-8 text) and `Label` (0 negative, 1 positive).

```bash
python -m persisent.cli train \
  --train data/local/train.csv \
  --validation data/local/validation.csv \
  --output runs/persisentnet \
  --architecture prose \
  --embedding trainable \
  --input-unit words \
  --device gpu
```

Use `--device cpu` for CPU training. Optional flags: `--architecture figure`, `--embedding frozen`, `--input-unit subwords`, `--oversample`, `--seed 2000`, and `--epochs 1..50`. The default optimizer is Adam (0.001), batch size 128, binary cross-entropy, and early stopping patience 5.

Each run saves `best.keras`, `history.csv`, `run.json`, and `validation_metrics.json` locally. Training opens only the supplied train/validation files and refuses an existing output directory. An interrupted run must be restarted in a new directory.

## Evaluation and inference

Evaluate only after freezing the model and configuration. Do not use the test set for model selection.

```bash
python -m persisent.cli evaluate \
  --run runs/persisentnet \
  --train data/local/train.csv \
  --validation data/local/validation.csv \
  --test data/local/test.csv \
  --device gpu
```

The evaluator checks saved train/validation hashes, checkpoint identity and cross-partition normalized-text overlap. It writes aggregate accuracy, class metrics, ROC-AUC, average precision and confusion matrix.

```bash
python -m persisent.cli predict \
  --run runs/persisentnet \
  "این کتاب بسیار خوب است"
```

Only load trusted model checkpoints. Keep datasets and generated weights private unless redistribution rights are established.

## Tests

```bash
python -m unittest discover -s tests -v
```

Synthetic fixtures exercise binary data loading, overlap checks, truncation, training-only oversampling and aggregate metrics. TensorFlow tests cover model architecture, padding invariance and serialization. These software tests are not benchmark results.

## Citation

Please cite the paper if using this implementation. See [CITATION.cff](CITATION.cff).

## Third-party assets

This repository does not license any third-party research data, pretrained embeddings, publication text or model weights. Obtain them under their respective terms.
