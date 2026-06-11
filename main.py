from transformers import AutoTokenizer

# ============================================================
# Main
# ============================================================

from src.config import Config
from src.dataset import (
    download_dataset,
    load_official_split,
    build_hf_dataset,
)
from src.model import create_model
from src.training import create_trainer


def main():

    config = Config()

    download_dataset(config.data_dir)

    train_df, test_df = (
        load_official_split(
            config.data_dir
        )
    )

    if config.debug:

        train_df = train_df.sample(
            config.debug_train_size,
            random_state=42,
        )

        test_df = test_df.sample(
            config.debug_test_size,
            random_state=42,
        )

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name
    )

    train_dataset = build_hf_dataset(
        train_df,
        tokenizer,
        config.max_length,
    )

    test_dataset = build_hf_dataset(
        test_df,
        tokenizer,
        config.max_length,
    )

    model = create_model(
        config.model_name,
        config.num_labels
    )

    trainer = create_trainer(
        model,
        train_dataset,
        test_dataset,
        config,
    )

    trainer.train()

    results = trainer.evaluate()

    print(results)

    trainer.save_model("./saved_model")
    tokenizer.save_pretrained("./saved_model")


if __name__ == "__main__":
    main()