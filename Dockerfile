# colabfold-cuda: native CUDA protein structure prediction in a container.
#
# Multi-stage:
#   build:   nvidia/cuda 12.8.1 devel (nvcc 12.8, cuBLAS 12.8, g++ 13) compiles the cf- ports for
#            CUDA_ARCHS. No GPU, driver or nvidia-smi is needed at build time - build.sh's --archs
#            compiles for named compute capabilities instead of the local card.
#   runtime: nvidia/cuda 12.8.1 base plus exactly what the binaries need at run time:
#              libcublas-12-8  the dense-matrix libraries the ports link (-lcublas -lcublasLt)
#              libzstd1        the decompressor the weights reader dlopens (libzstd.so.1)
#              curl gzip ca-certificates  the weight fetcher and MMseqs2 client shell out to them
#            The CUDA runtime itself is statically linked (nvcc's default); the driver
#            (libcuda.so.1) comes from the host GPU stack at run time (nvidia-container-toolkit
#            or Apptainer --nv), so the image starts, featurises and searches without a GPU.
#
# Build (from the repository root, with the cpp/ submodule checked out):
#   podman build --build-arg GIT_SHA=$(git rev-parse HEAD) \
#                --build-arg CPP_SHA=$(git -C cpp rev-parse HEAD) \
#                -t colabfold-cuda:dev .
# See CONTAINER.md for run, Apptainer conversion, and the build arguments.

ARG CUDA_VERSION=12.8.1
ARG OS_VERSION=ubuntu24.04
# compute capabilities the ports are compiled for (build.sh --archs): 75 T4, 80 A100, 86 A10/L30,
# 89 L4/L40, 90 H100/H200/GH200, 100 B200, 120 RTX PRO 6000 and the RTX 50-series - plus the last
# one's PTX, which newer cards JIT. 100 and 120 need CUDA 12.8 or newer.
# PORTS: the ports to build (build.sh's names); the README's default set.
ARG CUDA_ARCHS="75 80 86 89 90 100 120"
ARG PORTS="af3 af2 ef2 bioemu2"
# provenance: git rev-parse HEAD of this repository and of its cpp/ submodule
ARG GIT_SHA=unknown
ARG CPP_SHA=unknown
# For a fully pinned build, pass both base references with a digest, e.g.
#   --build-arg BASE_IMAGE=docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:4b9ed5fa...
ARG BASE_IMAGE=docker.io/nvidia/cuda:${CUDA_VERSION}-devel-${OS_VERSION}
ARG BASE_RUNTIME=docker.io/nvidia/cuda:${CUDA_VERSION}-base-${OS_VERSION}

FROM ${BASE_IMAGE} AS build

# re-declared without defaults: they inherit the values above (or the --build-arg overrides)
ARG CUDA_ARCHS
ARG PORTS
ARG GIT_SHA
ARG CPP_SHA

RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . /src

# build.sh refuses an empty cpp/ too, but say why first. --rpath points the binaries at the
# cuBLAS the runtime stage ships (verified there under /usr/local/cuda/lib64).
RUN test -f cpp/featurise/featurise.cpp || \
      { echo 'cpp/ (the sokrypton/colabfold-cpp submodule) is missing: run "git submodule update --init" and build the image again' >&2; exit 1; } \
 && bash build.sh --archs="${CUDA_ARCHS}" --rpath=/usr/local/cuda/lib64 ${PORTS}

# collect only the built executables (the cf-*.arch stamp files stay behind)
RUN mkdir /out \
 && for f in /src/cf-*; do [ -x "$f" ] && cp "$f" /out/ || true; done \
 && cp /src/cpp/featurise/featurise /out/featurise \
 && ls -1 /out

FROM ${BASE_RUNTIME}

ARG CUDA_VERSION
ARG OS_VERSION
ARG BASE_IMAGE
ARG BASE_RUNTIME
# digest of BASE_RUNTIME as pulled for this build; update it together with BASE_RUNTIME
ARG BASE_DIGEST=sha256:e711c99333fdfe8ae1e677b4972be6c5021f0128a1d31f775c7e58d88921b6a9
ARG CUDA_ARCHS
ARG PORTS
ARG GIT_SHA
ARG CPP_SHA

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      libcublas-12-8 cuda-cupti-12-8 libzstd1 curl gzip ca-certificates \
      jq parallel \
 && rm -rf /var/lib/apt/lists/*

COPY --from=build /out/ /opt/localfold/
COPY fixtures/af3-jobs/ /opt/localfold/examples/af3-jobs/
COPY container/entrypoint.sh /usr/local/bin/entrypoint.sh

# the featuriser's names (featurise.cpp dispatches on argv[0]); its provenance record; and a
# non-root user whose home holds the weights cache. The binaries stay root-owned (not writable
# at run time); only /work and the user's home are writable.
RUN mkdir -p /usr/share/doc/colabfold-cuda /work \
 && for n in af3-featurise af2-featurise ef2-featurise bioemu2-featurise resolve-templates chem-probe fetch-weights msa-search; do \
      ln -s featurise /opt/localfold/$n; \
    done \
 && printf 'image=colabfold-cuda\nrevision=%s\ncpp-submodule=%s\ncuda=%s\nbase-build=%s\nbase-runtime=%s\nbase-runtime-digest=%s\ncuda-archs=%s\nports=%s\ncublas=%s\ncupti=%s\n' \
      "$GIT_SHA" "$CPP_SHA" "$CUDA_VERSION" "$BASE_IMAGE" "$BASE_RUNTIME" "$BASE_DIGEST" "$CUDA_ARCHS" "$PORTS" \
      "$(dpkg-query -W -f='${Version}' libcublas-12-8)" \
      "$(dpkg-query -W -f='${Version}' cuda-cupti-12-8)" \
      > /usr/share/doc/colabfold-cuda/BUILD-INFO \
 && groupadd -g 10001 localfold \
 && useradd -m -u 10001 -g 10001 -s /bin/bash -d /home/localfold localfold \
 && chown localfold:localfold /home/localfold /work \
 && chmod +x /usr/local/bin/entrypoint.sh

ENV PATH=/opt/localfold:${PATH} \
    HOME=/home/localfold
# GNU parallel otherwise asks for its citation once, which would hang a batch job
ENV PARALLEL=--will-cite

WORKDIR /work
USER localfold

LABEL org.opencontainers.image.title="colabfold-cuda" \
      org.opencontainers.image.description="Native CUDA protein structure prediction: AlphaFold 3 and the models built on it, AlphaFold 2, ESMFold2, BioEmu2 and more, as standalone cf- commands" \
      org.opencontainers.image.url="https://sokrypton.github.io/colabfold-cuda/" \
      org.opencontainers.image.source="https://github.com/sokrypton/colabfold-cuda" \
      org.opencontainers.image.documentation="https://github.com/sokrypton/colabfold-cuda/blob/main/CONTAINER.md" \
      org.opencontainers.image.licenses="Beerware" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.version="${GIT_SHA}" \
      org.opencontainers.image.base.name="${BASE_RUNTIME}" \
      org.opencontainers.image.base.digest="${BASE_DIGEST}"

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["cf-af3", "--help"]
