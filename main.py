import warnings

from original.config import get_config
from original.train import train_model


def main():
    warnings.filterwarnings("ignore")
    config=get_config()
    train_model(config)


if __name__ == "__main__":
    main()
