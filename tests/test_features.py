import numpy as np
import pytest

from sklearn.base import clone
from scipy import sparse

from src.features import URLFeatureExtractor


URLS = [
    "https://example.com/home",
    "https://example.org/news",
    "http://192.0.2.10/report",
]


def test_structural_features_shape():
    extractor = URLFeatureExtractor()
    result = extractor._extract_structural_features(URLS)

    assert result.shape == (3, 10)


def test_url_length():
    extractor = URLFeatureExtractor()
    result = extractor._extract_structural_features(URLS)

    assert result[0, 0] == len(URLS[0])


def test_entropy():
    assert URLFeatureExtractor._shannon_entropy("aaaa") == 0
    assert URLFeatureExtractor._shannon_entropy("abcd") == 2


def test_ip_detection():
    assert URLFeatureExtractor._is_ip_address(
        "http://192.0.2.10/report"
    )

    assert not URLFeatureExtractor._is_ip_address(
        "https://example.com"
    )


def test_combined_features():
    extractor = URLFeatureExtractor()
    result = extractor.fit_transform(URLS)

    assert result.shape[0] == 3
    assert result.shape[1] > 10
    assert sparse.issparse(result) and result.format == "csr"
    assert np.all(result.data >= 0)


def test_unseen_data():
    extractor = URLFeatureExtractor().fit(URLS)
    result = extractor.transform(["example.net"])

    assert np.all(result.data >= 0)


def test_transform_before_fit():
    extractor = URLFeatureExtractor()

    with pytest.raises(ValueError):
        extractor.transform(URLS)


def test_sklearn_clone():
    extractor = URLFeatureExtractor(max_features=2000)
    copied = clone(extractor)

    assert copied.max_features == 2000


def test_pipeline_integration():
    from sklearn.pipeline import Pipeline
    from sklearn.naive_bayes import MultinomialNB

    pipeline = Pipeline([
        ("features", URLFeatureExtractor()),
        ("classifier", MultinomialNB())
    ])

    pipeline.fit(URLS, [0, 0, 1])

    predictions = pipeline.predict(URLS)

    assert len(predictions) == len(URLS)
