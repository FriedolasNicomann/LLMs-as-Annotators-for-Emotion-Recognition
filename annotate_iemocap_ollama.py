#!/usr/bin/env python3

from pathlib import Path
import csv
import pickle
import re
import time

from ollama import Client

# test txt to pickle
from src.txt_to_pickle import create_partial_reannotated_dataset

OLLAMA_HOST = "0"
MODEL_NAME = "qwen3.6:35b"

DATA_PATH = Path("./data/iemocap/IEMOCAP_features.pkl")
OUTPUT_PATH = Path("./data/llm_iemocap_annotations.txt")

LABELS = [
    "happiness",
    "sadness",
    "neutral",
    "anger",
    "excitement",
    "frustration",
]

SHORT_TO_FULL = {
    "hap": "happiness",
    "sad": "sadness",
    "neu": "neutral",
    "ang": "anger",
    "exc": "excitement",
    "fru": "frustration",
}


def build_prompt(sentence: str) -> str:
    labels = ", ".join(LABELS)
    return (
        "Your role is annotating emotions. "
        "Read the sentence and assign exactly one of these labels to it: "
        f"{labels}. "
        "Output must be only the label, one word.\n\n"
        f"Sentence: {sentence}"
    )


def normalize_label(response_text: str) -> str:
    text = response_text.strip().lower()

    for label in LABELS:
        if text == label:
            return label

    match = re.search(r"\b(happiness|sadness|neutral|anger|excitement|frustration)\b", text)
    if match:
        return match.group(1)

    return "invalid"


def load_iemocap_rows(data_path: Path) -> list[dict]:
    with open(data_path, "rb") as f:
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

    rows = []

    row_id = 0

    for video_id, sentences in video_sentences.items():
        if video_id in train_vid:
            split = "train"
        elif video_id in test_vid:
            split = "test"
        else:
            split = "unknown"

        for utterance_index, sentence in enumerate(sentences):
            original_short_label = video_labels[video_id][utterance_index]

            rows.append(
                {
                    "row_id": row_id,
                    "split": split,
                    "sentence": sentence,
                    "original_label": SHORT_TO_FULL.get(
                        original_short_label,
                        str(original_short_label),
                    ),
                }
            )
            row_id += 1

    return rows


def load_finished_ids(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()

    finished = set()

    with open(output_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            finished.add(row["row_id"])

    return finished


def annotate_sentence(client: Client, sentence: str) -> tuple[str, str]:
    response = client.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": build_prompt(sentence),
            }
        ],
        options={
            "seed": 34895734,
            "temperature": 0.0,
            "top_p": 1,
            "typical_p": 0.995,
        },
    )

    raw_response = response["message"]["content"].strip()
    label = normalize_label(raw_response)

    return label, raw_response


def main() -> None:
    client = Client(host=OLLAMA_HOST)

    rows = load_iemocap_rows(DATA_PATH)
    finished_ids = load_finished_ids(OUTPUT_PATH)

    output_exists = OUTPUT_PATH.exists()

    with open(OUTPUT_PATH, "a", encoding="utf-8", newline="") as f:
        fieldnames = [
            "row_id",
            "split",
            "sentence",
            "original_label",
            "llm_label",
            "raw_response",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")

        if not output_exists:
            writer.writeheader()

        for row in rows:
            if str(row["row_id"]) in finished_ids:
                continue

            llm_label, raw_response = annotate_sentence(client, row["sentence"])

            writer.writerow(
                {
                    **row,
                    "llm_label": llm_label,
                }
            )
            f.flush()

            print(
                f'row {row["row_id"]} '
                f'-> {llm_label} | {row["sentence"][:80]}'
            )

            time.sleep(0.2)
    
    create_partial_reannotated_dataset(
        original_pickle=DATA_PATH,
        annotation_file=OUTPUT_PATH,
        output_pickle=Path("./data/iemocap/IEMOCAP_features_partial_reannotated.pkl"),
    )


if __name__ == "__main__":
    main()
