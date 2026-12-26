"""Back up supplemental controls without placing private inputs in git."""
from pathlib import Path
from evidence import pack
from components import read
from restore_study import fingerprint
import sys


def record(group):
    if group=="own":
        assert all(fingerprint(p)==read(Path(p).with_suffix(".json"))["sha256"]
                   for p in ["out/train_own.npz","out/panel_teacher.npz"])
        pack("extra_capture", ["out/train_own.npz","out/train_own.json","out/panel_teacher.json",
            "out/panel_teacher.npz","out/latency.csv","out/latency.json","factor_capture.py",
            "templates5.log", "SOURCES.md", "SAMPLING.md", "latency_summary.py",
            "main_candidates.jsonl","outside_candidates.jsonl"])
    elif group=="factor":
        assert len(read("out/source_swap/index.json")["cells"])==9
        pack("swap_controls", [*Path("out/source_swap").glob("*"), *Path("fit/source_swap").glob("*"),
                             "factor_check5.log","factor_fit.py","factor_grade.py","SOURCES.md"])
    elif group=="random":
        assert len(read("out/unsorted/index.json"))==24
        pack("blind_sampling", [*Path("out/unsorted").glob("*"), *Path("fit/unsorted").glob("*"),
                              "randomlabels5.log","random_labels.py","random_grade.py","SAMPLING.md"])
    elif group=="references":
        assert Path("out/answers/references.npz").exists() and Path("fit/calibration.npz").exists()
        pack("references", [*Path("out").glob("panel_large.*"), *Path("out").glob("panel_nli*"),
            *Path("out/live").glob("*"), "out/answers/references.npz", "fit/calibration.npz",
            "out/answers/linear.json","fit/linear_audit.json","fit/environment.json",
            "out/panel.json","out/inverted.json","out/train_large.json", "package/models.json",
            *Path("package").glob("*.npz"), "package/delta.py", "package/versions.txt"])
    else:
        raise ValueError(group)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        record(name)
