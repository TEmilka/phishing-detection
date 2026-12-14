import math
import ipaddress
from functools import lru_cache
import numpy as np
from urllib.parse import urlparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.base import BaseEstimator, TransformerMixin
from scipy import sparse
import tldextract


# Offline public suffix list (bundled snapshot), same as in prepare_data.py.
# Without suffix_list_urls=() tldextract downloads the list from the internet,
# which makes results depend on the date of the run.
TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())


@lru_cache(maxsize=200000)
def _subdomain_of(host):
    return TLD_EXTRACTOR(host).subdomain


class URLFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract and combine multiple types of features from URLs."""

    # Keywords commonly found in phishing URLs
    PHISHING_KEYWORDS = ['login', 'verify', 'secure', 'account', 'update', 'bank', 'paypal']

    def __init__(self, max_features=1000):
        """Initialize the feature extractor."""
        self.max_features = max_features
        self.tfidf_vectorizer = None
        self.scaler = None

    def fit(self, urls, y=None):
        """
        Fit TF-IDF vectorizer and MinMaxScaler on training URLs.

        Args:
            urls: List or array of URL strings

        Returns:
            self
        """
        # Fit TF-IDF on character n-grams (3,5)
        self.tfidf_vectorizer = TfidfVectorizer(
            analyzer='char',
            ngram_range=(3, 5),
            max_features=self.max_features,
            lowercase=True
        )
        self.tfidf_vectorizer.fit(urls)

        # Fit MinMaxScaler on structural features
        structural_features = self._extract_structural_features(urls)
        self.scaler = MinMaxScaler(feature_range=(0, 1), clip=True)
        self.scaler.fit(structural_features)

        return self

    def transform(self, urls):
        """
        Extract and combine all features for given URLs.

        Args:
            urls: List or array of URL strings

        Returns:
            scipy.sparse matrix with combined features (TF-IDF + scaled structural features)
        """
        if self.tfidf_vectorizer is None or self.scaler is None:
            raise ValueError("Extractor must be fit before transform. Call fit() first.")

        # TF-IDF features
        tfidf_features = self.tfidf_vectorizer.transform(urls)

        # Structural features
        structural_features = self._extract_structural_features(urls)
        scaled_structural = self.scaler.transform(structural_features)

        # Verify all scaled features are non-negative (required by MultinomialNB)
        if np.any(scaled_structural < 0):
            raise ValueError(
                f"Scaled features contain negative values (min: {scaled_structural.min()}). "
                "This violates MultinomialNB requirements."
            )

        # Convert scaled structural features to sparse matrix
        structural_sparse = sparse.csr_matrix(scaled_structural)

        # Combine features
        combined_features = sparse.hstack([tfidf_features, structural_sparse], format='csr')

        return combined_features

    def fit_transform(self, urls, y=None, **fit_params):

        return self.fit(urls).transform(urls)

    def _extract_structural_features(self, urls):
        features = []

        for url in urls:
            feature_vector = []

            # 1. URL length
            feature_vector.append(len(url))

            # 2. Number of dots
            feature_vector.append(url.count('.'))

            # 3. Number of hyphens
            feature_vector.append(url.count('-'))

            # 4. Number of digits
            feature_vector.append(sum(1 for c in url if c.isdigit()))

            # 5. Presence of '@' symbol
            feature_vector.append(1 if '@' in url else 0)

            # 6. Presence of 'https://'
            feature_vector.append(1 if url.lower().startswith('https://') else 0)

            # 7. IP address detection
            feature_vector.append(1 if self._is_ip_address(url) else 0)

            # 8. Subdomain depth
            depth = self._get_subdomain_depth(url)
            feature_vector.append(depth)

            # 9. Number of keywords
            keyword_count = self._count_keywords(url)
            feature_vector.append(keyword_count)

            # 10. Shannon entropy of domain
            entropy = self._shannon_entropy(self._extract_domain(url))
            feature_vector.append(entropy)

            features.append(feature_vector)

        return np.array(features, dtype=np.float32)

    @staticmethod
    def _is_ip_address(url):
        try:
            parsed = urlparse(url if '://' in url else f'http://{url}')
            host = parsed.netloc or parsed.path.split('/')[0]
            # Remove port if present
            host = host.split(':')[0]
            # Try to parse as IP address
            ipaddress.ip_address(host)
            return True
        except ValueError:
            return False

    @staticmethod
    def _extract_domain(url):
        try:
            parsed = urlparse(url if '://' in url else f'http://{url}')
            domain = parsed.netloc or parsed.path.split('/')[0]
            return domain
        except Exception:
            return url

    @staticmethod
    def _get_subdomain_depth(url):
        try:
            parsed = urlparse(url if '://' in url else f'http://{url}')
            domain = parsed.netloc or parsed.path.split('/')[0]
            # Remove port if present
            domain = domain.split(':')[0]
            
            # Use tldextract (offline) to properly parse subdomain
            subdomain = _subdomain_of(domain)
            
            # Count subdomain levels (split by dots)
            if subdomain:
                depth = subdomain.count('.') + 1
            else:
                depth = 0
            
            return depth
        except Exception:
            return 0

    def _count_keywords(self, url):
        url_lower = url.lower()
        count = sum(1 for keyword in self.PHISHING_KEYWORDS if keyword in url_lower)
        return count

    @staticmethod
    def _shannon_entropy(domain):
        if not domain:
            return 0.0

        # Calculate frequency of each character
        char_counts = {}
        for char in domain:
            char_counts[char] = char_counts.get(char, 0) + 1

        # Calculate entropy
        entropy = 0.0
        length = len(domain)
        for count in char_counts.values():
            probability = count / length
            if probability > 0:
                entropy -= probability * math.log2(probability)

        return entropy
