from __future__ import annotations


def main() -> None:
    import torch

    print(f"torch={torch.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda_device={torch.cuda.get_device_name(0)}")
        print(f"cuda_version={torch.version.cuda}")


if __name__ == "__main__":
    main()
