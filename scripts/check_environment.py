import sys
import importlib
import platform
from pathlib import Path


LIBRARIES = [
    "torch",
    "torchvision",
    "numpy",
    "scipy",
    "pandas",
    "cv2",
    "PIL",
    "skimage",
    "sklearn",
    "joblib",
    "transformers",
    "huggingface_hub",
    "safetensors",
    "matplotlib",
    "seaborn",
    "fastapi",
    "uvicorn",
    "python_multipart",
    "tqdm",
    "yaml",
    "requests",
    "pytest",
    "httpx",
]


def check_environment():
    print("=" * 55)
    print("VERIVISION AI - ENVIRONMENT VERIFICATION")
    print("=" * 55)

    print(f"Python: {platform.python_version()}")
    print(f"Operating System: {platform.system()}")
    print(f"Python Executable: {sys.executable}")

    failed = []

    if sys.version_info[:2] != (3, 11):
        failed.append("Python version")

    if sys.prefix == sys.base_prefix:
        failed.append("Virtual environment")

    print("\nLIBRARY VERIFICATION")
    print("-" * 55)

    for library in LIBRARIES:
        try:
            module = importlib.import_module(library)
            version = getattr(module, "__version__", "Available")
            print(f"[PASS] {library}: {version}")
        except Exception as error:
            print(f"[FAIL] {library}: {error}")
            failed.append(library)

    print("\nGPU VERIFICATION")
    print("-" * 55)

    try:
        import torch

        print(f"PyTorch Version: {torch.__version__}")
        print(f"CUDA Available: {torch.cuda.is_available()}")
        print(f"CUDA Version: {torch.version.cuda}")

        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")

            memory = torch.cuda.get_device_properties(0).total_memory
            print(f"GPU Memory: {memory / (1024 ** 3):.2f} GB")

            x = torch.ones((2, 2), device="cuda")
            result = x @ x

            torch.cuda.synchronize()

            if not torch.all(result == 2).item():
                raise RuntimeError("Incorrect GPU computation")

            print("[PASS] GPU computation successful")

        else:
            print("[FAIL] CUDA unavailable")
            failed.append("CUDA")

    except Exception as error:
        print(f"[FAIL] GPU computation: {error}")
        failed.append("GPU computation")

    print("\nCONFIGURATION VERIFICATION")
    print("-" * 55)

    try:
        import yaml

        root = Path(__file__).resolve().parents[1]
        config_path = root / "configs" / "config.yaml"

        with open(config_path, encoding="utf-8") as file:
            config = yaml.safe_load(file)

        print(f"Project: {config['project']['name']}")
        print(f"Model: {config['semantic']['model_name']}")

        print("[PASS] Configuration loaded successfully")

    except Exception as error:
        print(f"[FAIL] Configuration: {error}")
        failed.append("Configuration")

    print("\n" + "=" * 55)

    if not failed:
        print("ENVIRONMENT SETUP SUCCESSFUL")
        print("VeriVision AI is ready for development.")
    else:
        print("ENVIRONMENT SETUP INCOMPLETE")
        print("Failed checks:", ", ".join(failed))
        sys.exit(1)

    print("=" * 55)


if __name__ == "__main__":
    check_environment()
