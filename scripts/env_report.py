#!/usr/bin/env python
"""Step 1: environment / GPU check. Writes reports/env_report.md.

Usage: python scripts/env_report.py [--out reports/env_report.md]
"""
import argparse
import importlib
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sh(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"<error: {e}>"


def read(path):
    try:
        return Path(path).read_text().strip()
    except Exception:
        return None


def block(title, text):
    return f"### {title}\n\n```\n{text}\n```\n"


def gpu_section(lines, summary):
    lines.append("## GPU\n")
    lines.append(block("nvidia-smi", sh("nvidia-smi")))
    q = sh("nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version,mig.mode.current "
           "--format=csv,noheader")
    lines.append(block("nvidia-smi --query-gpu (name, mem total, mem used, driver, MIG)", q))
    lines.append(block("nvidia-smi compute apps (other processes)",
                       sh("nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv") or "none"))
    n = len([l for l in q.splitlines() if l.strip()])
    if n > 1:
        lines.append(block("nvidia-smi topo -m", sh("nvidia-smi topo -m")))
    summary["gpu_query"] = q


def torch_section(lines, summary):
    lines.append("## PyTorch\n")
    try:
        import torch
    except ImportError:
        lines.append("torch not installed\n")
        summary["cuda"] = False
        return
    info = {
        "torch.__version__": torch.__version__,
        "torch.version.cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda.is_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
    }
    summary["cuda"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        info["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        cap = torch.cuda.get_device_capability(0)
        info["compute_capability"] = cap
        try:
            info["is_bf16_supported (incl. emulation)"] = torch.cuda.is_bf16_supported()
            info["is_bf16_supported (native)"] = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:
            info["is_bf16_supported"] = torch.cuda.is_bf16_supported()
        summary["bf16_native"] = cap[0] >= 8
        free, total = torch.cuda.mem_get_info()
        info["mem_get_info free/total (GiB)"] = f"{free / 2**30:.2f} / {total / 2**30:.2f}"
        summary["mem_total_gib"] = total / 2**30
        summary["mem_free_gib"] = free / 2**30

        # matmul throughput
        res = {}
        for name, dt in [("fp32", torch.float32), ("fp32+tf32", torch.float32), ("fp16", torch.float16)]:
            torch.backends.cuda.matmul.allow_tf32 = name == "fp32+tf32"
            a = torch.randn(4096, 4096, device="cuda", dtype=dt)
            b = torch.randn(4096, 4096, device="cuda", dtype=dt)
            for _ in range(3):
                a @ b
            torch.cuda.synchronize()
            iters = 20
            t = time.time()
            for _ in range(iters):
                a @ b
            torch.cuda.synchronize()
            dt_s = time.time() - t
            res[name] = 2 * 4096**3 * iters / dt_s / 1e12
            del a, b
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.empty_cache()
        info["matmul 4096^2 TFLOPS"] = {k: round(v, 2) for k, v in res.items()}
        summary["tflops"] = res
    lines.append("```\n" + "\n".join(f"{k}: {v}" for k, v in info.items()) + "\n```\n")


def sys_section(lines, summary):
    lines.append("## CPU / RAM / Disk\n")
    cpu_max = read("/sys/fs/cgroup/cpu.max") or read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    mem_max = read("/sys/fs/cgroup/memory.max") or read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    cg_cpus = None
    if cpu_max and cpu_max.split()[0] != "max":
        parts = cpu_max.split()
        if len(parts) == 2:
            cg_cpus = int(parts[0]) / int(parts[1])
    cg_mem = None
    if mem_max and mem_max != "max" and mem_max.isdigit():
        cg_mem = int(mem_max) / 2**30
    summary["nproc"] = int(sh("nproc") or 0)
    summary["cg_cpus"] = cg_cpus
    summary["cg_mem_gib"] = cg_mem
    lines.append(block("CPU", f"nproc: {summary['nproc']}\nos.cpu_count: {os.cpu_count()}\n"
                              f"cgroup cpu.max: {cpu_max}  (=> {cg_cpus} CPUs)"))
    lines.append(block("RAM (free -h; note: shows host RAM, cgroup limit is the real cap)",
                       sh("free -h") + f"\n\ncgroup memory.max: {mem_max}  (=> {cg_mem} GiB)"))
    shm = shutil.disk_usage("/dev/shm")
    summary["shm_gib"] = shm.total / 2**30
    lines.append(block("/dev/shm", sh("df -h /dev/shm")))
    wd = shutil.disk_usage(ROOT)
    summary["disk_free_gib"] = wd.free / 2**30
    lines.append(block("df -h (work dir, /, /tmp)", sh(f"df -h {ROOT} / /tmp")))
    lines.append(block("mount of work dir (findmnt -T)", sh(f"findmnt -T {ROOT}")))


def runtime_section(lines, summary):
    lines.append("## Runtime environment\n")
    k8s = os.environ.get("KUBERNETES_SERVICE_HOST")
    jup = {k: v for k, v in os.environ.items() if "JUPYTER" in k}
    summary["k8s"] = bool(k8s)
    txt = [f"KUBERNETES_SERVICE_HOST: {k8s}",
           f"JUPYTER* env: {list(jup) or 'none'}",
           f"hostname: {platform.node()}",
           f"VSCODE / code-server env: {[k for k in os.environ if k.startswith('VSCODE')][:5]}",
           f"jupyterhub proc: {sh('pgrep -a -f jupyterhub | head -3') or 'none'}",
           f"timeout/idle env: {[k for k in os.environ if 'IDLE' in k.upper() or 'TIMEOUT' in k.upper()]}"]
    lines.append("```\n" + "\n".join(txt) + "\n```\n")


PKGS = ["torch", "torchvision", "timm", "segmentation_models_pytorch", "skimage", "scipy", "numpy",
        "cv2", "albumentations", "pandas", "matplotlib", "tensorboard", "wandb", "yaml", "pytest", "tqdm"]


def sw_section(lines, summary):
    lines.append("## Software\n")
    env = "conda" if os.environ.get("CONDA_PREFIX") else ("venv" if sys.prefix != sys.base_prefix else "system")
    out = [f"python: {sys.version.split()[0]} ({sys.executable})", f"env type: {env}", ""]
    missing = []
    for p in PKGS:
        try:
            m = importlib.import_module(p)
            out.append(f"{p:30s} {getattr(m, '__version__', '?')}")
        except Exception:
            out.append(f"{p:30s} NOT INSTALLED")
            missing.append(p)
    summary["missing"] = missing
    lines.append("```\n" + "\n".join(out) + "\n```\n")


def net_section(lines, summary):
    lines.append("## Network / Git\n")
    out = []
    for u in ["https://zenodo.org", "https://github.com", "https://pypi.org"]:
        out.append(f"{u}: HTTP {sh(f'curl -sI -o /dev/null -w %{{http_code}} -m 10 {u}')}")
    out.append("")
    out.append(sh("git --version"))
    out.append("ssh: " + (sh("ssh -o BatchMode=yes -T git@github.com") if shutil.which("ssh") else "ssh not installed"))
    out.append("gh: " + (sh("gh auth status") if shutil.which("gh") else "gh not installed"))
    out.append("git credential.helper: " + (sh("git config --get credential.helper") or "none"))
    out.append("git remote: " + sh(f"git -C {ROOT} remote -v | head -1"))
    lines.append("```\n" + "\n".join(out) + "\n```\n")


def recommend(summary):
    r = ["## Recommended settings\n"]
    bf16 = summary.get("bf16_native")
    prec = "bf16" if bf16 else "fp16 (AMP autocast + GradScaler)"
    r.append(f"- **Precision**: {prec}" + ("" if bf16 else " — GPU has no native bf16 (compute capability < 8.0)."))
    mem = summary.get("mem_total_gib", 0)
    # rough: R50-DeepLabV3+ OS16, fp16, 512 crop ~ 1.3-1.6 GB/sample incl. activations
    bs = max(1, int((mem - 1.5) / 1.5))
    r.append(f"- **Batch size (512 crop, fp16)**: ~{min(bs, 16)} (estimate; Step 7 measures it exactly)")
    cpus = summary.get("cg_cpus") or summary.get("nproc") or 4
    r.append(f"- **num_workers**: {max(1, min(int(cpus) - 1, 8))} (CPU limit {cpus}; /dev/shm {summary.get('shm_gib', 0):.1f} GiB)")
    r.append("")
    r.append("## Risks\n")
    if mem < 16:
        r.append(f"- **GPU memory {mem:.1f} GiB < 16 GiB** (instruction stop condition). 1024 full-res val inference "
                 "is fine, but training batch at 512 crop is limited; may need grad accumulation.")
    if not bf16:
        r.append("- No native bf16 → fp16 AMP; watch for overflow/NaN (GradScaler).")
    if summary.get("disk_free_gib", 0) < 10:
        r.append(f"- Work dir free space only {summary['disk_free_gib']:.1f} GiB (persistent volume). OCELOT zip is "
                 "~0.3 GB so data fits, but checkpoints (~160 MB each) must be pruned (keep best+last only).")
    if summary.get("shm_gib", 0) < 2:
        r.append("- /dev/shm small → use few workers.")
    if summary.get("k8s"):
        r.append("- Kubernetes pod: only the work-dir volume is persistent; `/` and `/tmp` are ephemeral overlay. "
                 "Session/pod restarts kill processes → run training with nohup + resume from last.pt.")
    if summary.get("missing"):
        r.append(f"- Missing packages: {', '.join(summary['missing'])} → install in Step 2.")
    r.append("")
    r.append("## Pass criteria\n")
    r.append(f"- CUDA available: {'PASS' if summary.get('cuda') else 'FAIL'}")
    r.append(f"- GPU memory >= 16 GB: {'PASS' if mem >= 16 else 'FAIL'} ({mem:.1f} GiB)")
    r.append(f"- Disk space for data: {'PASS' if summary.get('disk_free_gib', 0) > 2 else 'FAIL'} "
             f"({summary.get('disk_free_gib', 0):.1f} GiB free)")
    return "\n".join(r) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "env_report.md"))
    args = ap.parse_args()
    lines = [f"# Environment report\n\nGenerated: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n"]
    summary = {}
    for f in (gpu_section, torch_section, sys_section, runtime_section, sw_section, net_section):
        f(lines, summary)
    lines.append(recommend(summary))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(recommend(summary))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
