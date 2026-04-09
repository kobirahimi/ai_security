import argparse
from huggingface_hub import snapshot_download


MODELS = {
    "qwen": "mlx-community/Qwen2.5-3B-Instruct-4bit",
    "llama": "mlx-community/Llama-3.2-3B-Instruct-4bit",
}


def download_model(model_key: str):
    model_id = MODELS[model_key]
    print(f"Downloading {model_id}...")
    snapshot_download(model_id)
    print(f"Downloaded {model_id}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download MLX models")
    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()) + ["all"],
        default="all",
        help="Which model to download",
    )
    args = parser.parse_args()

    if args.model == "all":
        for key in MODELS:
            download_model(key)
    else:
        download_model(args.model)
