# Data access

The original PersiSentNet study uses ParsTweet and Digikala data. Contact the relevant dataset authors or custodians to request the original research files and any applicable authorization. Access to the exact original experiment is not guaranteed.

The repository accepts user-provided UTF-8 CSV partitions. Each file must contain both binary classes.

| Column | Required | Description |
|---|---|---|
| Comment | Yes | Review or tweet text |
| Label | Yes | 0 = negative, 1 = positive |
| product_id, user_id, source_group, record_id | Optional | Grouping/identity columns for cross-partition leakage checks |

Prepare fixed disjoint train, validation and test sets before training. Clean neutral, missing and conflicting rows and resolve duplicates according to the dataset's documented label policy. For reviews, use product- and user-disjoint group partitions where identifiers are available. If grouping columns are supplied, use them consistently in all partitions. The loader rejects duplicate normalized texts, cross-partition overlap, empty identifiers and unexpected labels; it does not guarantee absence of semantic near-duplicates or leakage through unavailable identifiers.

Store your authorized CSVs in `data/local/`. Do not commit them to Git. The code may not establish that any alternative dataset is identical to the original published benchmark.

## Publicly Available Alternative Datasets

Researchers may use the following publicly accessible datasets for training, evaluation, and further research with PersiSentNet:

| Dataset | Description | Access |
|---|---|---|
| Digikala Sample Dataset | A publicly released sample of 10,000 Persian product reviews | [GitHub](https://github.com/mosiomohsen/persian-sentiment-analysis-using-fastText-word-embedding-and-pseudo-labeling) |
| Digikala Comments and Products | A large-scale collection of Persian e-commerce reviews and product information | [Hugging Face](https://huggingface.co/datasets/RadeAI/Digikala_comments_products) |
| Exa-PSD | A Persian Twitter dataset for sentiment analysis | [GitHub](https://github.com/exaco/Exa-PSD) |
| Sentiment DKSF | A Persian sentiment dataset containing Digikala and SnappFood reviews | [Hugging Face](https://huggingface.co/datasets/hezarai/sentiment-dksf) |

These datasets may require preprocessing, binary label mapping, and appropriate partitioning before use with PersiSentNet.

They are provided as alternative research resources and are not necessarily identical to the datasets used in the original publication. Researchers should review the applicable dataset terms and cite the respective sources.

## Embeddings

BPEmb pretrained Persian subword model: <https://bpemb.h-its.org/fa/>. The asset helper retrieves the specified 200,000-piece, 100-dimensional configuration, verifies SHA-256 and checks alignment. The pretrained files are not bundled; consult upstream rights and cite the asset provider as appropriate.

## Rights

Access to a dataset is not permission to redistribute its contents. This project does not distribute raw reviews, tweets, datasets, model weights or pretrained assets.
