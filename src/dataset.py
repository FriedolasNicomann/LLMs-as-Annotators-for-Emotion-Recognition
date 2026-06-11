from pathlib import Path
import pickle
import shutil

import kagglehub
import pandas as pd
from datasets import Dataset

from src.config import LABEL_MAP


def download_dataset(data_dir: Path) -> None:

    data_dir.mkdir(parents=True, exist_ok=True)

    if (data_dir / "IEMOCAP_features.pkl").exists():
        print("Dataset already exists.")
        return

    download_path = kagglehub.dataset_download(
        "columbine/iemocap"
    )

    shutil.copytree(
        download_path,
        data_dir,
        dirs_exist_ok=True
    )

    print(f"Dataset saved to {data_dir}")


def load_official_split(
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    with open(data_dir / "IEMOCAP_features.pkl", "rb") as f:

        (
            _,
            _,
            video_labels,
            _,
            _,
            _,
            video_sentences,
            train_vid,
            test_vid,
        ) = pickle.load(f, encoding="latin1")

    train_texts, train_labels = [], []
    test_texts, test_labels = [], []

    for vid in video_sentences:

        if vid in train_vid:
            train_texts.extend(video_sentences[vid])
            train_labels.extend(video_labels[vid])

        elif vid in test_vid:
            test_texts.extend(video_sentences[vid])
            test_labels.extend(video_labels[vid])

        else:
            raise ValueError(f"Video ID {vid} not found in train or test splits.")

    train_df = pd.DataFrame({
        "text": train_texts,
        "emotion": train_labels
    })

    test_df = pd.DataFrame({
        "text": test_texts,
        "emotion": test_labels
    })

    train_df["emotion_name"] = (
        train_df["emotion"].map(LABEL_MAP)
    )

    test_df["emotion_name"] = (
        test_df["emotion"].map(LABEL_MAP)
    )

    return train_df, test_df


def build_hf_dataset(
    df: pd.DataFrame,
    tokenizer,
    max_length: int,
) -> Dataset:

    dataset = Dataset.from_pandas(
        df[["text", "emotion"]]
    )

    dataset = dataset.rename_column(
        "emotion",
        "labels"
    )

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    dataset = dataset.map(
        tokenize,
        batched=True,
    )

    dataset.set_format("torch")

    return dataset