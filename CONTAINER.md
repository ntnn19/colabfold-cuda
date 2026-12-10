# The container image

`colabfold-cuda` in a container: the `cf-` commands built for every card the README supports
(T4 through Blackwell), with the CUDA libraries they need bundled, so an HPC node needs only
its driver and Apptainer - no CUDA toolkit, no Python, no conda. Multi-stage:

- **build**: `nvidia/cuda:12.8.1-devel-ubuntu24.04` (nvcc 12.8, cuBLAS 12.8, g++ 13) runs
  `bash build.sh --archs=...`. No GPU, driver or `nvidia-smi` is needed to build.
- **runtime**: `nvidia/cuda:12.8.1-base-ubuntu24.04` plus exactly what the binaries touch at
  run time: `libcublas-12-8` (linked), `cuda-cupti-12-8` (`--profile` dlopens it),
  `libzstd1` (the weights reader dlopens `libzstd.so.1`), `curl`, `gzip` and
  `ca-certificates` (the weight fetcher and MMseqs2 client shell out to them), and
  `jq` and `parallel` for job files and batch runs. The CUDA runtime itself is statically
  linked (nvcc's default); the driver (`libcuda.so.1`) comes from the host GPU stack.
  Runs as the non-root user `localfold` (uid/gid 10001); `WORKDIR /work` is the mount point.

Built in: `cf-af3`, `cf-af2`, `cf-ef2`, `cf-bioemu2` (the default set - add more with `PORTS`), the
featuriser tools (`fetch-weights`, `msa-search`, `af3-featurise`, ...), and AlphaFold 3's
example jobs as `/opt/localfold/examples/af3-jobs/`.

## Build

From the repository root, with the `cpp/` submodule checked out (`git submodule update --init`):

```
podman build --build-arg GIT_SHA=$(git rev-parse HEAD) \
             --build-arg CPP_SHA=$(git -C cpp rev-parse HEAD) \
             -t colabfold-cuda:dev .
```

`GIT_SHA` becomes `org.opencontainers.image.revision`. Other build arguments:

| argument | default | what |
|---|---|---|
| `GIT_SHA` / `CPP_SHA` | `unknown` | this repository's HEAD and the `cpp/` submodule's commit (provenance) |
| `CUDA_ARCHS` | `75 80 86 89 90 100 120` | compute capabilities for `build.sh --archs`; the last one's PTX serves newer cards through JIT. 100 and 120 need CUDA 12.8+ |
| `PORTS` | `af3 af2 ef2` | which ports to build (build.sh's names: `msap mfold bioemu2 rfd4p` are the others) |
| `CUDA_VERSION`, `OS_VERSION` | `12.8.1`, `ubuntu24.04` | the base images' tag |
| `BASE_IMAGE`, `BASE_RUNTIME` | see the Dockerfile | the full base references; pin with `@sha256:...` for a fully reproducible build (update `BASE_DIGEST` with them) |

To trim the build, name fewer cards: `--build-arg CUDA_ARCHS="80 90"` for A100/H100 only.

## Tag and push

```
podman tag localhost/colabfold-cuda:dev registry.example.org/hpc/colabfold-cuda:12.8.1
podman push registry.example.org/hpc/colabfold-cuda:12.8.1
```

## Run (Docker or Podman, with a GPU)

```
podman run --rm --device nvidia.com/gpu=all -v $PWD:/work localhost/colabfold-cuda:dev \
    cf-af3 --sequence=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE \
           --out=/work/6mrr.pdb
```

- Docker uses `--gpus all` in place of `--device nvidia.com/gpu=all` (and needs the NVIDIA
  container toolkit installed).
- The entrypoint takes a `cf-` command and its arguments; anything else (`bash`, ...) is
  executed as it is, so `podman run IMAGE bash` gives a shell.
- The first fold downloads its weights (2.1 GB for this default set) to
  `$HOME/.cache/localfold` - inside the container unless you name a place on the mount:
  `--weights-dir=/work/weights`. A folder kept beside the job makes the download once.
- AlphaFold 3's weights ask for DeepMind's terms (academic non-commercial) once; a script
  answers with `--accept-model-terms=alphafold3`, which the entrypoint passes straight
  through to the command.
- `--search` sends sequences to the public ColabFold MMseqs2 server (`api.colabfold.com`).

## Apptainer / Singularity on HPC

```
podman save localhost/colabfold-cuda:dev -o colabfold-cuda.tar
apptainer build colabfold-cuda.sif docker-archive://colabfold-cuda.tar
# ...or build straight from a registry it was pushed to:
apptainer build colabfold-cuda.sif docker://registry.example.org/hpc/colabfold-cuda:12.8.1
```

`apptainer build` needs no root, and neither does running the SIF. The image's entrypoint
becomes the runscript:

```
apptainer run --nv colabfold-cuda.sif cf-af3 --help
apptainer run --nv --bind /scratch:/work colabfold-cuda.sif \
    cf-af3 --job=/opt/localfold/examples/af3-jobs/kras_g12c_sotorasib.json \
           --weights-dir=/work/weights --accept-model-terms=alphafold3 \
           --out=/work/kras.pdb
apptainer exec --nv colabfold-cuda.sif fetch-weights --weights-dir=/scratch/weights af3 model_1_ptm ef2
```

- `--nv` binds the node's NVIDIA driver into the container; nothing else is needed of the node.
- Apptainer passes your own `$HOME` through, so without `--weights-dir` the weights land in
  `~/.cache/localfold` on the cluster as usual; name a directory on scratch for a shared copy.
- Weights can be fetched on a login node (no GPU there, either): `apptainer exec --nv` is not
  needed for `fetch-weights`, which runs on any node.
- The container writes nothing outside the mounts and its own `$HOME`; it needs no network
  unless a fold downloads weights, searches alignments or fetches CCD components.

Many folds on many nodes: `--batch=<file>` folds every line of a file in one process; GNU
`parallel` (in the image) spreads files across the GPUs a node gives it.

## Provenance

```
podman inspect localhost/colabfold-cuda:dev --format '{{json .Labels}}'
podman run --rm localhost/colabfold-cuda:dev cat /usr/share/doc/colabfold-cuda/BUILD-INFO
```

The labels carry the standard OCI fields (`revision` is the `GIT_SHA` build argument, plus
title, description, source, licenses and the base image's name and digest); `BUILD-INFO`
records the same and the built ports, archs, CUDA version and the exact cuBLAS/CUPTI package
versions.

## Validation

Built and tested with Podman 5.4.2 on an x86_64 host with an RTX PRO 6000 Blackwell
(compute capability 12.0):

- image builds; labels and `BUILD-INFO` verified (`revision` = the injected commit SHA);
- `cf-af3 --help` runs without a GPU or driver; `ldd` shows every library resolved
  (cuBLAS from the image's `/usr/local/cuda/lib64`, no `libcuda.so.1` - the driver only
  matters when folding);
- the README's first fold, all four commands, in the container with the GPU passed through:
  `cf-af3` on the KRAS–sotorasib job (weights, CCD and terms flag), `cf-af3 --model=boltz2
  --search`, `cf-af2 --search` and `cf-ef2` - structures and confidence files written to the
  bind-mounted host directory as the non-root user; warm folds ~0.3-0.4 s;
- `cf-bioemu2 --samples=10` on the same sequence: ensemble of 10 structures after its
  ~1 GB weight download;
- featuriser run (`af3-featurise`) without a GPU and offline, and a write test to a
  bind-mounted directory.

Not tested here: an actual Apptainer build/run of the SIF (no Apptainer on the build host) and
the gates (`python3 <port>/gate.py`), which are not part of the image.
