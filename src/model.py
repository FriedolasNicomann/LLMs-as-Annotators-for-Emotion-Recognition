from transformers import (
    AutoModelForSequenceClassification
)

from src.config import LABEL_MAP


def create_model(model_name: str, num_labels: int) -> AutoModelForSequenceClassification:

    id2label = LABEL_MAP

    label2id = {
        value: key
        for key, value in id2label.items()
    }

    return (
        AutoModelForSequenceClassification
        .from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
        )
    )