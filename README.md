# Phishing and Malicious URL Detection Using TF-IDF and Naive Bayes

## Project objective

Detection of phishing URLs using textual and structural
features combined with machine learning classifiers.

The project compares Multinomial Naive Bayes and Linear SVM
in the context of enterprise email security gateways.

## Threat model

**Adversary profile:** Active attacker. The adversary creates
phishing URLs and domains that impersonate banks and other
trusted services, and modifies them to evade the filter.

**Interface available to the adversary:** Black-box. The
adversary can submit URLs to the classifier and observe the
decision (phishing / legitimate), but has no access to the
trained model weights or the decision threshold.

**Kerckhoffs's principle:** We assume the adversary knows the
algorithm (TF-IDF + Naive Bayes), the feature set, the source
code and the public training dataset. The only secret is the
trained model (its weights and decision threshold), which plays
the role of the key. Security must not rely on hiding the method.

**Success criteria** (measured on the independent test set,
with phishing as the positive class):

- F1-score > 0.92
- False Positive Rate < 2%

## Dataset

Source:
https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls

- Original records: 549346
- Clean records: 506374
- Training records: 366093
- Validation records: 66668
- Test records: 73613

The dataset was divided by registered domains to prevent
domain overlap between training, validation and test sets.

## Feature extraction

- Character-level TF-IDF (3-5 grams)
- Ten structural URL features
- Shannon entropy
- MinMax scaling
- Sparse feature representation

## Evaluated models

- DummyClassifier
- Multinomial Naive Bayes
- Linear Support Vector Machine

Hyperparameters were evaluated using five-fold grouped
cross-validation.

TF-IDF vocabulary sizes of 1000, 10000 and 30000 were compared.

## Final test results

Selected model: LinearSVC with 30000 TF-IDF features
and 10 structural features.

| Metric | Result |
|---|---:|
| Accuracy | 0.9512 |
| Precision | 0.9404 |
| Recall | 0.8472 |
| F1-score | 0.8914 |
| False Positive Rate | 0.0166 |
| ROC-AUC | 0.9813 |
| Average Precision | 0.9602 |

The FPR requirement was satisfied, while the required
F1-score was not achieved.

## Security analysis (evasion attacks)

Black-box attacks from the threat model were applied to the
phishing URLs from the test set that the model detected
correctly (`src/attack.py`). Evasion rate = share of modified
URLs that are no longer flagged.

| Attack | LinearSVC | Naive Bayes |
|---|---:|---:|
| 1. Homoglyphs (Cyrillic look-alikes in host) | 4.09% | 5.29% |
| 2. Hyphen inserted in domain | 3.37% | 6.20% |
| 3. Padding with legitimate words in path | 68.58% | 70.20% |
| 4. Trusted domain as subdomain | 11.66% | 16.66% |
| 5. Percent-encoding of path | 19.05% | 47.77% |
| Control: random padding of equal length | 2.10% | 3.13% |

The most effective attack only appends words that are typical
of legitimate URLs in the public training data. The control
attack shows that the effect comes from the words, not from
the change of length.

### Adversarial training

The LinearSVC model was retrained with one attacked copy of
every training phishing URL (`src/adversarial_training.py`).

| | Original | Adversarial |
|---|---:|---:|
| Clean test F1 | 0.8914 | 0.8925 |
| Clean test FPR | 1.66% | 1.76% |
| Attack 3 (same words) | 68.58% | 0.00% |
| Attack 3 with other words | 44.78% | 51.74% |

Adversarial training blocks the known attacks without hurting
clean performance, but an adaptive attacker who changes the
padding words still evades the filter about half of the time.

## Installation

Python 3.12 was used on Ubuntu.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Download the dataset and place it in:

    data/raw/phishing_site_urls.csv

## Reproduction

    python -m src.prepare_data
    python -m pytest tests/ -v
    python -m src.train
    python -m src.tune
    python -m src.extended_features
    python -m src.calibrate
    python -m src.make_figures
    python -m src.evaluate
    python -m src.error_analysis
    python -m src.attack
    python -m src.adversarial_training
    python -m src.make_report_figures

Hyperparameter tuning may take more than one hour.
Adversarial training takes several minutes.

## Limitations

- The dataset contains URLs rather than complete email messages.
- Classification is based on lexical and structural information.
- No live website content is analyzed.
- Performance may change over time due to dataset drift.
- The classifier should complement other security mechanisms.
- Hyperparameters were tuned with 1000 TF-IDF features and
  reused for 10000 and 30000 features.
- Almost no URLs in the dataset contain a scheme, so the
  HTTPS feature is nearly constant.
- Some errors suggest label noise in the dataset.

## Results

Experimental metrics are stored in results/.
Generated figures are stored in results/figures/.
The IEEE report and its figures are stored in report/.
