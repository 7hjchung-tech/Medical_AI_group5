# Environment report

Generated: 2026-10-18 12:35:50 UTC

## GPU

### nvidia-smi

```
Sun Oct 18 12:35:50 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 615.71.09              KMD Version: 615.71.09     CUDA UMD Version: 13.4     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 2080 Ti     On  |   00000000:DA:00.0 Off |                  N/A |
|  0%   30C    P8              2W /  250W |       1MiB /  11264MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```

### nvidia-smi --query-gpu (name, mem total, mem used, driver, MIG)

```
NVIDIA GeForce RTX 2080 Ti, 11264 MiB, 1 MiB, 615.71.09, [N/A]
```

### nvidia-smi compute apps (other processes)

```
pid, process_name, used_gpu_memory [MiB]
```

## PyTorch

```
torch.__version__: 2.5.1+cu124
torch.version.cuda: 12.4
cudnn: 90100
cuda.is_available: True
device_count: 1
devices: ['NVIDIA GeForce RTX 2080 Ti']
compute_capability: (7, 5)
is_bf16_supported (incl. emulation): True
is_bf16_supported (native): False
mem_get_info free/total (GiB): 10.42 / 10.58
matmul 4096^2 TFLOPS: {'fp32': 11.52, 'fp32+tf32': 12.86, 'fp16': 57.64}
```

## CPU / RAM / Disk

### CPU

```
nproc: 8
os.cpu_count: 80
cgroup cpu.max: max 100000  (=> None CPUs)
```

### RAM (free -h; note: shows host RAM, cgroup limit is the real cap)

```
total        used        free      shared  buff/cache   available
Mem:           376Gi        33Gi       174Gi       410Mi       168Gi       339Gi
Swap:             0B          0B          0B

cgroup memory.max: 17179869184  (=> 16.0 GiB)
```

### /dev/shm

```
Filesystem      Size  Used Avail Use% Mounted on
tmpfs            16G     0   16G   0% /dev/shm
```

### df -h (work dir, /, /tmp)

```
Filesystem      Size  Used Avail Use% Mounted on
/dev/rbd0       5.0G  1.2G  3.9G  24% /home/coder
overlay         458G  306G  128G  71% /
overlay         458G  306G  128G  71% /
```

### mount of work dir (findmnt -T)

```
TARGET      SOURCE    FSTYPE OPTIONS
/home/coder /dev/rbd0 xfs    rw,relatime,nouuid,attr2,inode64,logbufs=8,logbsize=64k,sunit=128,swidth=128,noquota
```

## Runtime environment

```
KUBERNETES_SERVICE_HOST: 10.96.0.1
JUPYTER* env: none
hostname: coder-7hjchung-medicalimage
VSCODE / code-server env: ['VSCODE_PROXY_URI', 'VSCODE_ESM_ENTRYPOINT', 'VSCODE_HANDLES_SIGPIPE', 'VSCODE_CWD', 'VSCODE_RECONNECTION_GRACE_TIME']
jupyterhub proc: 1876 /bin/sh -c pgrep -a -f jupyterhub | head -3
timeout/idle env: []
```

## Software

```
python: 3.10.12 (/usr/bin/python3)
env type: system

torch                          2.5.1+cu124
torchvision                    0.20.1+cu124
timm                           NOT INSTALLED
segmentation_models_pytorch    NOT INSTALLED
skimage                        NOT INSTALLED
scipy                          1.10.1
numpy                          1.23.5
cv2                            NOT INSTALLED
albumentations                 NOT INSTALLED
pandas                         2.0.1
matplotlib                     3.7.1
tensorboard                    2.17.1
wandb                          NOT INSTALLED
yaml                           5.4.1
pytest                         NOT INSTALLED
tqdm                           NOT INSTALLED
```

## Network / Git

```
https://zenodo.org: HTTP 200
https://github.com: HTTP 200
https://pypi.org: HTTP 200

git version 2.34.1
ssh: ssh not installed
gh: gh not installed
git credential.helper: none
git remote: origin	https://github.com/7hjchung-tech/Medical_AI_group5.git (fetch)
```

## Recommended settings

- **Precision**: fp16 (AMP autocast + GradScaler) — GPU has no native bf16 (compute capability < 8.0).
- **Batch size (512 crop, fp16)**: ~6 (estimate; Step 7 measures it exactly)
- **num_workers**: 7 (CPU limit 8; /dev/shm 16.0 GiB)

## Risks

- **GPU memory 10.6 GiB < 16 GiB** (instruction stop condition). 1024 full-res val inference is fine, but training batch at 512 crop is limited; may need grad accumulation.
- No native bf16 → fp16 AMP; watch for overflow/NaN (GradScaler).
- Work dir free space only 3.8 GiB (persistent volume). OCELOT zip is ~0.3 GB so data fits, but checkpoints (~160 MB each) must be pruned (keep best+last only).
- Kubernetes pod: only the work-dir volume is persistent; `/` and `/tmp` are ephemeral overlay. Session/pod restarts kill processes → run training with nohup + resume from last.pt.
- Missing packages: timm, segmentation_models_pytorch, skimage, cv2, albumentations, wandb, pytest, tqdm → install in Step 2.

## Pass criteria

- CUDA available: PASS
- GPU memory >= 16 GB: FAIL (10.6 GiB)
- Disk space for data: PASS (3.8 GiB free)
