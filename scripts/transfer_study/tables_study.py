"""Pin source tables and benchmark releases. No model output is used in sampling."""
from pathlib import Path
from time import sleep
import json
import requests
from huggingface_hub import hf_hub_download

from fetch import fetch, SOURCES
from restore_study import fingerprint

EXT = {
    "mqp": "https://raw.githubusercontent.com/curai/medical-question-pair-dataset/"
           "6c7f7fd7a53cedc6fec105c0c6cb78f2e9a82cd1/mqp.csv",
    "pit": "https://raw.githubusercontent.com/cocoxu/SemEval-PIT2015/"
           "310bec1f90f0ce3b6cc115051140e34c462d9110/data/SemEval-PIT2015-github.zip",
    "opus": "https://huggingface.co/datasets/GEM/opusparcus/resolve/"
            "1ab1a79663150745f60dff20e601342672ccd29d/test.jsonl",
    "stsh": "https://huggingface.co/datasets/impresso-project/sts-h-paraphrase-detection/"
            "resolve/0b7653736215f1da30a59bbebd06754d37d31be4/data/test-00000-of-00001.parquet",
}
HERE = Path("tables")


def download(name, url):
    p = HERE / name
    if not p.exists():
        for i in range(4):
            try:
                r = requests.get(url, timeout=75)
                r.raise_for_status()
                assert len(r.content) > 5000 and b"<html" not in r.content[:200]
                p.write_bytes(r.content)
                break
            except (requests.RequestException, AssertionError):
                if i == 3:
                    raise
                sleep(2**i)
    return p


def main():
    HERE.mkdir(exist_ok=True)
    info = {}
    def add(name, p, source):
        dest = HERE / name
        if not dest.exists():
            dest.symlink_to(p.resolve())
        info[name] = dict(sha256=fingerprint(dest), source=source, size=dest.stat().st_size)
        print(name, info[name]["size"], info[name]["sha256"], flush=True)

    reference = json.loads(Path("run/sources.json").read_text())["files"]
    for g in ("qqp", "paws", "redis"):
        splits = ["test", "train"]
        if g == "paws":
            splits.insert(1, "validation")
        for split in splits:
            tag = f"{g}-{split}"
            key = g + "/" + split
            p = fetch(g, split)
            add(tag, p, [*SOURCES[g][:2], p.name])
            if key in reference:
                assert info[tag]["sha256"] == reference[key]["digest"]
    for name, url in EXT.items():
        add(name, download(name, url), url)
    assert info["opus"]["sha256"] == "3566d2537e3e2c40509ca373b3cd9a06fa999529bd1cd615634e35cdecd98980"
    Path("blind/releases.json").write_text(json.dumps(info, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
