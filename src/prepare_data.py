import json
from pathlib import Path
from functools import lru_cache
from urllib.parse import urlsplit

import pandas as pd
import tldextract
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data/raw/phishing_site_urls.csv"
PROCESSED_DIR = ROOT / "data/processed"
RESULTS_DIR = ROOT / "results"
RANDOM_STATE = 42

extractor = tldextract.TLDExtract(
    suffix_list_urls=()
)


@lru_cache(maxsize=200000)
def registered_domain(host):
    extracted = extractor(host)
    return extracted.top_domain_under_public_suffix or host


def get_domain(url):
    try:
        parsed = urlsplit(
            url if "://" in url else "//" + url
        )
        host = (parsed.hostname or "").lower().rstrip(".")

        if not host:
            return None

        return registered_domain(host)

    except ValueError:
        return None


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_PATH)

    initial_count = len(df)
    print("Initial records:", initial_count)

    df = df.dropna(subset=["URL", "Label"])
    df["URL"] = df["URL"].str.strip()
    df["Label"] = df["Label"].str.strip().str.lower()

    df = df[df["URL"] != ""]

    if not df["Label"].isin(["good", "bad"]).all():
        raise ValueError("Unexpected class labels")

    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates()

    conflicts = df.groupby("URL")["Label"].nunique()
    conflicting_urls = conflicts[conflicts > 1].index

    df = df[~df["URL"].isin(conflicting_urls)].copy()

    df["Label"] = df["Label"].map({
        "good": 0,
        "bad": 1
    }).astype(int)

    print("Removed duplicates:", duplicates)
    print("Conflicting URLs:", len(conflicting_urls))

    print("Extracting registered domains...")
    df["Domain"] = df["URL"].map(get_domain)

    invalid_domains = int(df["Domain"].isna().sum())
    df = df.dropna(subset=["Domain"]).reset_index(drop=True)

    print("Invalid domains:", invalid_domains)
    print("Clean records:", len(df))

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=RANDOM_STATE
    )

    temp_idx, test_idx = next(
        splitter.split(df, groups=df["Domain"])
    )

    temp = df.iloc[temp_idx]
    test = df.iloc[test_idx]

    splitter_val = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15 / 0.85,
        random_state=RANDOM_STATE
    )

    train_idx, val_idx = next(
        splitter_val.split(temp, groups=temp["Domain"])
    )

    train = temp.iloc[train_idx]
    val = temp.iloc[val_idx]

    splits = {
        "train": train,
        "val": val,
        "test": test
    }

    # Check domain overlap between all splits
    for first, second in [
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ]:
        overlap = set(splits[first]["Domain"]) & set(
            splits[second]["Domain"]
        )

        print(f"Domain overlap {first}/{second}: {len(overlap)}")

        assert not overlap, "Domain leakage detected"

    assert sum(len(part) for part in splits.values()) == len(df)

    statistics = {
        "initial_records": initial_count,
        "removed_duplicates": duplicates,
        "conflicting_urls": len(conflicting_urls),
        "invalid_domains": invalid_domains,
        "clean_records": len(df),
        "random_state": RANDOM_STATE,
        "splits": {}
    }

    for name, part in splits.items():
        part[["URL", "Label", "Domain"]].to_csv(
            PROCESSED_DIR / f"{name}.csv",
            index=False
        )

        statistics["splits"][name] = {
            "records": len(part),
            "domains": int(part["Domain"].nunique()),
            "legitimate": int((part["Label"] == 0).sum()),
            "phishing": int((part["Label"] == 1).sum()),
            "phishing_ratio": float(part["Label"].mean())
        }

        print(
            f"{name}: {len(part)} records | "
            f"phishing: {part['Label'].mean():.2%}"
        )

    with open(RESULTS_DIR / "data_statistics.json", "w") as file:
        json.dump(statistics, file, indent=4)

    print("Data preparation completed successfully.")


if __name__ == "__main__":
    main()
