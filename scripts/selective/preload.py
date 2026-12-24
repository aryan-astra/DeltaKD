"""Cache pinned base weights once on the Colab host."""
from huggingface_hub import snapshot_download

REVISIONS={
    "student":("Qwen/Qwen3-0.6B","c1899de289a04d12100db370d81485cdf75e47ca"),
    "teacher":("Qwen/Qwen3-1.7B","70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
}

if __name__ == '__main__':
    for name,rev in REVISIONS.values():
        print(name,rev,flush=True)
        print(snapshot_download(name, revision=rev, max_workers=3,
                                allow_patterns=["*.json","*.safetensors","*.txt","*.jinja"]),flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import get_peft_model, LoraConfig
    print("Imports ready")
