"""Download immutable public checkpoints. Do not load remote model code."""
from huggingface_hub import snapshot_download

LARGE = ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554")
ENTAIL = ("MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", "6f5cf0a2b59cabb106aca4c287eed12e357e90eb")


if __name__ == "__main__":
    for repo, rev in (ENTAIL, LARGE):
        print(repo, rev, flush=True)
        snapshot_download(repo, revision=rev, max_workers=2, allow_patterns=[
            "*.model", "*.safetensors", "*.jinja", "*.json", "*.txt", "*.bpe"])
        print("Downloaded", repo, flush=True)
