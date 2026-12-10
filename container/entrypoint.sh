#!/bin/sh
# colabfold-cuda image entrypoint; in Apptainer/Singularity this is the runscript.
#
# One model, one command: run the image with a cf- command and its arguments.
# Anything that is not a cf- command is executed as it is, so `run IMAGE bash`
# gives a shell inside the image.
set -eu

dir=/opt/localfold

if [ "$#" -eq 0 ]; then
  echo "colabfold-cuda - native CUDA protein structure prediction; one model, one command."
  echo
  echo "commands built into this image:"
  for b in "$dir"/cf-*; do [ -x "$b" ] && echo "  $(basename "$b")"; done
  echo
  echo "also here: fetch-weights (weights before the job), msa-search, and the featurisers;"
  echo "/usr/share/doc/colabfold-cuda/BUILD-INFO records what was built and against what."
  echo
  echo "examples:"
  echo "  podman run --rm -v \$PWD:/work IMAGE cf-af3 --sequence=SEQ --out=/work/kras.pdb"
  echo "  apptainer run --nv colabfold-cuda.sif cf-af3 --help"
  exit 64
fi

case "$1" in
  cf-*)
    cmd="$1"; shift
    if [ ! -x "$dir/$cmd" ]; then
      echo "$cmd is not in this image; built here:" >&2
      for b in "$dir"/cf-*; do [ -x "$b" ] && echo "  $(basename "$b")" >&2; done
      exit 64
    fi
    exec "$dir/$cmd" "$@" ;;
  *) exec "$@" ;;
esac
