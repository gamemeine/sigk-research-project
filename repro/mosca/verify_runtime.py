import argparse
import importlib
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    import torch
    print("Interpreter:", sys.executable, "prefix:", sys.prefix, flush=True)
    print("Torch:", torch.__version__, "CUDA:", torch.version.cuda, flush=True)
    assert torch.cuda.is_available(), "CUDA unavailable"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    assert torch.ones(8, device="cuda").sum().item() == 8
    for name in ("mmcv", "pytorch3d._C", "torch_cluster", "torch_scatter", "simple_knn._C",
                 "diff_gaussian_rasterization._C", "diff_gaussian_rasterization_add3._C",
                 "lib_render.render_helper", "mosca_precompute", "mosca_reconstruct", "mosca_evaluate"):
        module = importlib.import_module(name)
        print(name, getattr(module, "__file__", ""), "PASS", flush=True)
    torch.cuda.synchronize()
    print("MOSCA RUNTIME PASS", flush=True)

if __name__ == "__main__":
    main()
