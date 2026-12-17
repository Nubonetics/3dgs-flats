"""Validate the Pixi CUDA runtime without launching training."""
from importlib import import_module

import torch


def main():
    for module in ("diff_gaussian_rasterization", "simple_knn._C", "torch_kdtree"):
        import_module(module)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not visible inside the Pixi environment")
    if torch.version.cuda != "12.1":
        raise RuntimeError(f"Expected PyTorch CUDA 12.1, got {torch.version.cuda}")
    x = torch.tensor([2.0], device="cuda")
    if (x * x).item() != 4.0:
        raise RuntimeError("CUDA tensor smoke test returned an unexpected value")
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}: {torch.cuda.get_device_name()}")


if __name__ == "__main__":
    main()
