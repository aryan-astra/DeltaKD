"""Seal once. Run paired analyses only against that exact prediction lock."""
from pathlib import Path
import subprocess
import sys
import os
import time
from registry import LOCK, read
from restore_study import fingerprint


def job(tag, cmd, cpu=False):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    begin = time.time()
    log = Path(tag+".log")
    # Preserve the original console diagnostics on retries.
    if log.exists():
        log = Path(f"{tag}-{time.time_ns()}.log")
    with log.open("x") as f:
        status = subprocess.run([sys.executable,"-u", *cmd.split()], env=env,
                                stdout=f, stderr=subprocess.STDOUT)
    print(tag, status.returncode, round(time.time()-begin,1),log, flush=True)
    status.check_returncode()


def run():
    if not LOCK.exists():
        job("pin5","supplemental_lock.py",True)
    assert LOCK.is_file()
    proof = read(LOCK)
    assert all(fingerprint(p)==d for p,d in proof["files"].items())
    assert all(fingerprint(p)==d for p,d in read("out/supplementary.json")["files"].items())
    print("Frozen",fingerprint(LOCK),flush=True)
    job("score5","metrics_study.py",True)
    job("paired5","intervals.py")
    job("swap5","factor_grade.py")
    job("ctrl5","random_grade.py")
    job("rotate_grades5","rotation_grade.py")
    job("requests5","one_grade.py")
    job("both5","teacher_comparison.py")
    job("others5","external.py",True)
    job("proof5","study_audit.py",True)
    job("checks5","make_check.py make",True)
    job("numpy5","recheck/verify_effects.py",True)
    job("release5","make_check.py release",True)


if __name__=="__main__":
    run()
