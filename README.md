# warp_ipc

<p align="center">
  <img src="assets/teaser_figure_hd.png" alt="Chain-driven wrecking ball colliding with a stack of tetrahedral bodies" width="900" />
</p>

GPU-accelerated IPC (Incremental Potential Contact) simulator built on [NVIDIA Warp](https://github.com/NVIDIA/warp).  
Ported from [libuipc](https://github.com/spiriMirror/libuipc) — scene definitions, material parameters, and example scripts closely follow the libuipc Python samples.

## Requirements

- CUDA Toolkit 12.x with a compatible NVIDIA driver

## Installation

```bash
conda create -n warp_ipc python=3.11
conda activate warp_ipc
pip install -r requirements.txt
```

## Quick Start

```bash
conda activate warp_ipc
cd /path/to/warp_ipc
python examples/wipc_01_hello.py
```

## License

Apache 2.0 — see [LICENSE](LICENSE).
