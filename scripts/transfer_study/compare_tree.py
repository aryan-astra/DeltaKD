"""Compare a read-only Git source tarball to the files actually in this Colab runtime."""
import json
from pathlib import Path
import sys
import tarfile
from restore_study import fingerprint


def main(path):
    report = {}
    with tarfile.open(path,"r:") as archive:
        for member in archive:
            if not member.isfile():
                continue
            f = Path(member.name).relative_to("scripts/transfer_study")
            assert not f.is_absolute() and ".." not in f.parts
            remote = Path("package/delta.py") if f.name=="delta.py" else f
            content = archive.extractfile(member).read().replace(b"\r\n",b"\n")
            if not remote.exists():
                status = "documentation" if f.suffix==".md" else "missing"
            elif content==remote.read_bytes():
                status = "identical"
            elif content.rstrip(b"\n")==remote.read_bytes().rstrip(b"\n"):
                status = "end-of-file"
            else:
                status = "different"
            report[str(f)] = status
    from collections import Counter
    counts = Counter(report.values())
    print(counts)
    for f,s in report.items():
        if s not in ("identical","documentation"):
            print(s,f)
    data = dict(git_tar_sha256=fingerprint(path), counts=counts, files=report)
    Path("grades",path.stem+"_comparison.json").write_text(json.dumps(data,indent=2, sort_keys=True))
    assert not counts["different"] and not counts["missing"]


if __name__=="__main__":
    main(Path(sys.argv[1]))
