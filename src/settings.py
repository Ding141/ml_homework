import tomllib
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "datasets" / "fashion10k"
EXPANDED_DATA_ROOT = DEFAULT_DATA_ROOT.with_name("fashion_ex")
DEFAULT_OUTPUT = PROJECT_ROOT / "runs"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "fashion10k.toml"

IMAGE_SIZE = 128
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
SEED = 42
STYLES = ("Bohemian", "Casual", "Chic", "Classic", "Formal", "Sports", "Urban", "Vintage")
STYLE_INDEX = {style: index for index, style in enumerate(STYLES)}
SCORE_METRICS = ("accuracy", "macro_f1", "mae", "rmse", "acc_at_1")
EXPERIMENTS = {
    1: "Style only",
    2: "Score only",
    3: "Shared CNN",
    4: "Style to score",
    5: "Score to style",
}


@dataclass(frozen=True)
class Experiment:
    backbone: str = "cnn"
    kernels: tuple = (3, 3, 3, 3)
    depths: tuple = (1, 1, 1, 1)
    widths: tuple = (32, 64, 128, 256)
    batch_norm: bool = False
    residual: bool = False
    image_size: int = IMAGE_SIZE
    keep_aspect: bool = False
    optimizer: str = "adam"
    learning_rate: float = LEARNING_RATE
    encoder_learning_rate: float | None = None
    warmup_epochs: int = 0
    augment: bool = False
    dropout: float = 0.0
    weight_decay: float = 0.0
    balance: str = ""
    score_weight: float = 1.0
    pretrained: bool = False
    frozen: bool = False
    tune_blocks: int = 0
    local_pool: bool = False
    reconstruction: str = ""
    mask_ratio: float | None = None
    curriculum: str = ""


def load_experiments(path):
    with path.open("rb") as file:
        spec = tomllib.load(file)
    definitions = spec["experiments"]

    def properties(name, parents=()):
        if name in parents:
            raise ValueError(f"Recursive experiment inheritance: {' -> '.join((*parents, name))}")
        fields = dict(definitions[name])
        parent = fields.pop("extends", None)
        return {**(properties(parent, (*parents, name)) if parent else {}), **fields}

    return spec["groups"], {name: Experiment(**properties(name)) for name in definitions}
