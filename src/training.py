from sklearn.metrics import (
    accuracy_score,
    f1_score,
)

from transformers import (
    TrainingArguments,
    Trainer,
)


def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = logits.argmax(axis=-1)

    return {
        "accuracy": accuracy_score(
            labels,
            predictions,
        ),
        "f1_weighted": f1_score(
            labels,
            predictions,
            average="weighted",
        ),
    }


def create_trainer(
    model,
    train_dataset,
    test_dataset,
    config,
):

    args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        num_train_epochs=config.epochs,
        weight_decay=0.01,
    )

    return Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )