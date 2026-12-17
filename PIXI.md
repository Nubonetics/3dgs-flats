# Pixi setup for Atlas

This is the Linux x86-64/NVIDIA environment for Gaussian Flats. On Atlas, run these commands in **Ubuntu WSL**, not Windows PowerShell. Native macOS is not a training platform for this CUDA implementation. Pixi on Mac can still resolve or check the Linux lockfile.

```sh
pixi lock --check
pixi install --locked
pixi run --locked setup-and-check
```

For individual steps, use `pixi run --locked build-cuda`, `pixi run --locked check-cuda`, or `pixi run --locked trainer-help`.

The manifest follows upstream `environment.yml`: Python 3.10, PyTorch 2.4.1, CUDA 12.1 and GCC 11. The compiled CUDA extensions require the pinned submodule revisions and the pinned `torch_kdtree` source. They are built into the Pixi environment by `build-cuda` rather than being compiled while solving the lock. This avoids needing a GPU during dependency resolution. The default CUDA architecture is `7.5` (Atlas RTX 2080); change `TORCH_CUDA_ARCH_LIST` in the manifest if targeting another NVIDIA card.

`check-cuda` imports all three extensions and executes a minimal CUDA tensor operation. It does not train or download a dataset. For a real run, follow the upstream README and provide the authorized dataset and per-plane training masks. The source repository's existing license continues to apply.

To update dependencies deliberately, edit `pixi.toml`, run `pixi lock`, and review the lockfile diff. Use `pixi install --locked` for unchanged environments.
