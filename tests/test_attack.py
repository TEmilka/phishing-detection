import random

from src.attack import (
    split_url,
    attack_homoglyphs,
    attack_hyphen,
    attack_benign_words,
    attack_subdomain_cloak,
    attack_percent_encoding,
    attack_random_padding,
    BENIGN_WORDS,
)


URL = "paypal-secure.com/login/verify.php?id=1"


def rng():
    return random.Random(0)


def test_split_url():
    assert split_url("http://a.com/x?y=1") == ("http://", "a.com", "/x?y=1")
    assert split_url("a.com") == ("", "a.com", "")


def test_homoglyphs_change_host_only():
    result = attack_homoglyphs(URL, rng())
    host, rest = result.split("/", 1)
    assert host != "paypal-secure.com"
    assert host.endswith(".com")
    assert rest == "login/verify.php?id=1"


def test_hyphen_in_registered_domain():
    assert attack_hyphen("www.paypal.com/x", rng()) == "www.pay-pal.com/x"
    assert attack_hyphen("abc.com", rng()) is None


def test_benign_words_and_control_have_same_length():
    words = attack_benign_words(URL, rng())
    control = attack_random_padding(URL, rng())
    assert words.endswith("/".join(BENIGN_WORDS))
    assert len(words) == len(control)


def test_subdomain_cloak_keeps_original_host():
    result = attack_subdomain_cloak(URL, rng())
    assert result.endswith(".paypal-secure.com/login/verify.php?id=1")


def test_percent_encoding_keeps_host():
    result = attack_percent_encoding(URL, rng())
    assert result.startswith("paypal-secure.com/")
    assert "%6C%6F%67%69%6E" in result  # "login"
    assert attack_percent_encoding("example.com", rng()) is None
