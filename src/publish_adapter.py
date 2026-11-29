import argparse

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True, help="for example UzmaSaiyed/ticket-extraction-lora")
    parser.add_argument("--folder", default="models/n2997_rank4")
    args = parser.parse_args()

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=args.folder, repo_id=args.repo_id, repo_type="model")
    print(f"uploaded to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()