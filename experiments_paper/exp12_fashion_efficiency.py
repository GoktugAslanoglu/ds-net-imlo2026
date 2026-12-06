from __future__ import annotations

import os


os.environ["DSNET_LATENCY_EXPERIMENT"] = "exp12_fashion_efficiency"
os.environ["DSNET_LATENCY_DATASET"] = "fashion_mnist"
os.environ["DSNET_LATENCY_IN_CHANNELS"] = "1"
os.environ["DSNET_LATENCY_CLASSES"] = "10"
os.environ["DSNET_LATENCY_IMAGE_SIZE"] = "28"
os.environ["DSNET_CHECKPOINT_EXPERIMENT"] = "exp04_clean_grayscale"

from .exp11_cifar_efficiency import main  # noqa: E402


if __name__ == "__main__":
    main()
