from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    data_dir: Path = Path("./data/iemocap")

    model_name: str = "roberta-base"

    max_length: int = 128
    batch_size: int = 16
    learning_rate: float = 2e-5
    epochs: int = 3

    num_labels: int = 6

    debug: bool = False
    debug_train_size: int = 500
    debug_test_size: int = 100


LABEL_MAP = {
    0: "hap",
    1: "sad",
    2: "neu",
    3: "ang",
    4: "exc",
    5: "fru",
}