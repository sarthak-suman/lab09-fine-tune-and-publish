import argparse

from huggingface_hub import HfApi

from share import ROOT, copy_model_card


def main():
    parser = argparse.ArgumentParser(description="Publish the ticket sorter model.")
    parser.add_argument("repo_id", help="Hugging Face model ID, such as owner/model")
    args = parser.parse_args()

    model_dir = ROOT / "model"
    if not (model_dir / "model.safetensors").is_file():
        parser.error("Run final_evaluation.py to create model/model.safetensors.")

    copy_model_card(model_dir)
    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", private=False, exist_ok=True)
    result = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=model_dir,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "README.md"],
    )
    print(result.commit_url)


if __name__ == "__main__":
    main()
