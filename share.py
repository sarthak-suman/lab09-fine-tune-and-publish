from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parent


def copy_model_card(model_dir):
    destination = Path(model_dir) / "README.md"
    copyfile(ROOT / "MODEL_CARD.md", destination)
    return destination


if __name__ == "__main__":
    print(copy_model_card(ROOT / "model"))
