"""GX10 only. No model, data downloads or package modifications."""
import platform
import sys
from importlib.metadata import version
from pathlib import Path


def main():
    if sys.version_info[:2] != (3, 12) or platform.machine() != "aarch64":
        raise RuntimeError("Run inside the GX10 NVIDIA PyTorch 25.08 container with Python 3.12")
    import torch
    print("Python", sys.executable, sys.version)
    print("Torch", torch.__version__, torch.__file__, "CUDA", torch.version.cuda)
    if "nv25.08" not in torch.__version__ or not torch.cuda.is_available():
        raise RuntimeError("Container NVIDIA torch missing or shadowed, or CUDA not available")
    if torch.version.cuda != "13.0" or torch.cuda.get_device_capability() != (12, 1):
        raise RuntimeError("Unexpected CUDA or GPU. Check the container and device selection.")
    print("GPU", torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability())
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 required for primary pilot")
    for line in Path(__file__).with_name("requirements-gx10.txt").read_text().splitlines():
        if "==" in line:
            name, expected = line.split("==")
            if version(name) != expected:
                raise RuntimeError(f"Expected {name} {expected}, found {version(name)}")
    from transformers import AutoProcessor, LlavaForConditionalGeneration
    print(AutoProcessor.__name__, LlavaForConditionalGeneration.__name__)
    for name in ("torchvision", "numpy", "requests", "typing-extensions"):
        print(name, version(name))
    x = torch.eye(32, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(x @ x, x)
    torch.testing.assert_close(torch.linalg.cholesky(x.double()), x.double())
    print("Runtime preflight passed. Run the tiny model tests before loading weights.")


if __name__ == "__main__":
    main()
