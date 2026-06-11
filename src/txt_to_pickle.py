import pickle
from pathlib import Path

import pandas as pd

LABEL_MAP = {
    "happiness": 0,
    "sadness": 1,
    "neutral": 2,
    "anger": 3,
    "excitement": 4,
    "frustration": 5,
}

def create_partial_reannotated_dataset(
    original_pickle: Path,
    annotation_file: Path,
    output_pickle: Path,
):
    with open(original_pickle, "rb") as f:
        (
            speakers,
            labels,
            video_labels,
            video_speakers,
            video_visual,
            video_audio,
            video_sentences,
            train_vid,
            test_vid,
        ) = pickle.load(f, encoding="latin1")

    df = pd.read_csv(annotation_file, sep="\t")

    # row_id -> llm label
    row_to_label = {
        int(row.row_id): LABEL_MAP[row.llm_label.strip().lower()]
        for row in df.itertuples()
    }

    annotated_rows = set(row_to_label.keys())

    new_speakers = {}
    new_labels = {}
    new_video_labels = {}
    new_video_speakers = {}
    new_video_visual = {}
    new_video_audio = {}
    new_video_sentences = {}

    current_row = 0

    for vid in video_sentences:

        kept_speakers = []
        kept_labels = []
        kept_video_labels = []
        kept_video_speakers = []
        kept_visual = []
        kept_audio = []
        kept_sentences = []

        for i in range(len(video_sentences[vid])):

            if current_row in annotated_rows:

                kept_sentences.append(video_sentences[vid][i])
                # kept_labels.append(row_to_label[current_row])
                kept_video_labels.append(row_to_label[current_row])

                if vid in speakers:
                    kept_speakers.append(speakers[vid][i])

                if vid in labels:
                    kept_labels.append(labels[vid][i])

                if vid in video_speakers:
                    kept_video_speakers.append(video_speakers[vid][i])

                if vid in video_visual:
                    kept_visual.append(video_visual[vid][i])

                if vid in video_audio:
                    kept_audio.append(video_audio[vid][i])

            current_row += 1

        # only keep videos with at least one annotated utterance
        if kept_sentences:
            new_video_sentences[vid] = kept_sentences
            new_video_labels[vid] = kept_video_labels

            if vid in speakers:
                new_speakers[vid] = kept_speakers

            if vid in labels:
                new_labels[vid] = kept_labels

            if vid in video_speakers:
                new_video_speakers[vid] = kept_video_speakers

            if vid in video_visual:
                new_video_visual[vid] = kept_visual

            if vid in video_audio:
                new_video_audio[vid] = kept_audio

    new_train_vid = [vid for vid in train_vid if vid in new_video_sentences]
    new_test_vid = [vid for vid in test_vid if vid in new_video_sentences]

    dataset = (
        new_speakers,
        new_labels,
        new_video_labels,
        new_video_speakers,
        new_video_visual,
        new_video_audio,
        new_video_sentences,
        new_train_vid,
        new_test_vid,
    )

    with open(output_pickle, "wb") as f:
        pickle.dump(dataset, f)

    print(
        f"Saved {len(df)} annotated utterances "
        f"across {len(new_video_sentences)} videos."
    )