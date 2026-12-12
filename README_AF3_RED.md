<!-- Added by Biomni -->
# Experimental native AF3-ReD support

**Historical v1 notes below. For the current standalone C++/CUDA compatibility
implementation, executed GPU checks, commands and remaining parity limits,
use `README_AF3_RED_V2.md` and the v2 validation ledger. Its status supersedes
the old statements below about unimplemented compatible RNG and untested CUDA.**

**Status: implemented in source; CPU tests pass; CUDA build and GPU inference
remain unvalidated.** Do not use this as a validated production replacement
until the GPU checks below pass on your host.

This feature adds repulsion from **previously generated conformations** inside
AF3 denoising. It is not a steric-clash penalty, a post-processing operation,
or an additional trained model. Inference remains C++/CUDA; Python/NumPy is
needed only for the optional numerical reference tests.

See `RED_NOTICE.md` and `RED_LICENSE` for original AF3-ReD attribution and
non-commercial/share-alike terms. Existing model-weight terms still apply.
All new code files and changed code blocks carry `Added by Biomni`.

## Same-seed comparison with vanilla AF3-ReD

**This is not a same-seed trajectory-compatible implementation of vanilla
AF3-ReD. The confidence-mask fix below does not fix the general prediction
mismatch.** In particular, Euler/Karras and `--msa-draw=pass` select analogous
algorithms, not identical random draws. Active ReD now prints this limitation
at run time.

- `af3/src/sampler.cuh` uses a SplitMix64-based hash and Box-Muller transform
  for initial/per-step atom noise, an `mt19937_64`/`normal_distribution` host
  stream for rigid augmentation, and `seed + sample_index * 2^32` for samples.
  Vanilla `diffusion_head.py` uses JAX split PRNG keys, shaped normal draws,
  and split per-sample keys. Giving the two programs the same integer seed
  therefore does not synchronize their initial noise, churn or augmentations,
  even before repulsion has any history.
- `cpp/featurise/msa_draw.h` uses its own partial shuffle and ascending selected
  row indices. Vanilla `network/featurization.py` uses padding-consistent JAX
  Gumbel sorting with row-mask logits. `--msa-draw=pass` disables native slot
  filling; it does not reproduce vanilla's row choices/order.
- Weight representation, model arithmetic and seed-dependent featurization
  must also match before near-identical end-to-end outputs can be expected.
  The native README describes int8 weight bundles and fast mixed-precision
  inference. `--exact` changes native arithmetic but does not replace its
  random streams, dequantize back to original weights, or reproduce JAX
  featurization.

### Confirmed source bug corrected

`af3/src/red_state.h` previously averaged first-seed CA pLDDT in double
precision. Vanilla `bias.create_plddt_mask` averages float32 confidence
outputs in float32 and uses a strict cutoff. With five synthetic values
`[60, 60, 60, 60, nextafter_float32(60, +inf)]`, the reference mean rounds to
60 (excluded), while the old native mean is about 60.00000076 (included).
That choice changes the frozen fit/force mask for every later seed.

The native reduction and cutoff comparison now use float32. New tests call
the actual `History::finishSeed` and unchanged extracted reference
`create_plddt_mask` function body. Seven reference comparison cases failed
before the correction and pass after it: three- and five-sample reductions
at three dense layouts, plus a nonrepresentable cutoff/frozen-mask case.
This is a threshold-edge correction, **not evidence that it caused the
reported CRBN mismatch**. Reduction-order and backend differences elsewhere
remain outside this patch's equivalence claim.

### What still needs to be done for trajectory parity

Compare the *first seed*, paired by seed/sample index rather than by winner:
it has no repulsive history. First match the featurized arrays and trunk
embeddings, then initial diffusion coordinates, rotations/translations and
per-step noise, then each denoiser output, and finally later-seed bias
gradients, masks and admission bits. A first-seed mismatch cannot be caused
by the ReD history force.

True same-seed parity requires a JAX-compatible key/draw path (including
Haiku's key consumption and padded shapes), matching MSA selection and
compatible weights/features. Those changes are **not implemented here**.
No CRBN input, weights or paired outputs were supplied; no CUDA compiler/GPU
was available. CUDA compilation and prediction-level parity remain untested.

## Build

Use the usual upstream Linux/NVIDIA prerequisites (CUDA toolkit and cuBLAS,
C++17 compiler, and the original runtime dependencies). The source archive
contains the shared `cpp` source, so no submodule fetch is needed to build it.
Git metadata, compiled binaries, caches and model weights are not included.

```bash
# Added by Biomni
cd colabfold-cuda
bash build.sh af3
./cf-af3 --help
```

The incremental build stamp includes the new `.h` files. The first command is
**a command to run on your CUDA host**, not a build that passed in the development
session. Keep a separately built, unmodified binary if you want to run the
baseline regression below.

## Ordinary single-seed folding stays supported

No ReD flags means the original sampler, seed grouping, model selection and
sampling defaults remain in use. ReD does not impose a two-seed requirement,
allocate history, alter the sampler or launch bias kernels while inactive.

```bash
# Added by Biomni
# Original behavior: one seed, one sample, no repulsive bias.
./cf-af3 --job=protein.json --seed=42 --samples=1 --out=normal.pdb

# Explicitly disabled, still one seed.
./cf-af3 --job=protein.json --seed=42 --no-repulsive-bias --out=disabled.pdb

# Zero weight is also inactive. No Euler/Karras override is required here.
./cf-af3 --job=protein.json --seed=42 \
  --repulsive-bias --bias-weight=0 --out=zero_weight.pdb
```

These inactive-path behaviors are checked by CPU option/wiring tests. Exact
real-inference equality against an unmodified binary still needs the GPU
regression below.

## Enable repulsive bias

Initially supported: **AlphaFold 3 only, one GPU, protein-containing inputs,
Euler updates on the Karras schedule with churn**. At least two seeds and three
selected protein CA atoms are required. At least three selected CAs must also
pass the first-seed mean-pLDDT filter.

```bash
# Added by Biomni
./cf-af3 --model=af3 --job=protein.json \
  --seeds=1,2,3 --samples=5 --steps=200 \
  --update=euler --schedule=karras \
  --repulsive-bias --bias-weight=100 --bias-sigma=2 \
  --out=red.pdb
```

Weight and width above are the supplied reference's defaults, **not target-
optimized recommendations**. Keep the seed order fixed when comparing settings.
The first seed establishes the history and is not biased. All samples of the
next seed share only the completed previous seeds' history; samples within a
seed do not repel one another. Each seed's confidence heads finish before
history is committed. The ordinary output naming, per-sample structures,
ranking and confidence files are retained.

For selected protein chains:

```bash
# Added by Biomni
./cf-af3 --model=af3 --job=complex.json --seeds=1,2,3 --samples=5 \
  --steps=200 --update=euler --schedule=karras \
  --repulsive-bias --fit-all=false --fit-chain=B,C --out=chains_BC.pdb
```

Chain IDs use the native input/output asymmetry IDs (A, B, ..., Z, AA, ...).
Requested chains without protein CAs are rejected. DNA, RNA, ligands and
padding are excluded from the direct bias. Other molecules can remain in the
AF3 input, but their prediction accuracy has not been validated by this port.

## Options

Use `--name=value` for values. Underscore aliases match the supplied Python
reference's flags, e.g. `--bias_weight=100`.

| Flag | Default | Meaning |
|---|---:|---|
| `--repulsive-bias[=true\|false]` | off | Opt in; `--no-repulsive-bias` disables |
| `--bias-weight=...` | 100 | Nonnegative weight; setting it also enables ReD, except zero is inactive |
| `--bias-sigma=...` | 2 | Gaussian base width, at least 0.1 |
| `--n-smooth=...` | 10 | Neighboring token radius on either side, within selected chains |
| `--bias-tmin=...` | 2 | Apply only when the **next scheduled** noise is strictly greater |
| `--bias-restrict=true\|false` | true | Admit references by final RMSD to the first seed's samples |
| `--cut-rmsd=...` | 0.5 | Strict admission cutoff in Å, effective with restriction |
| `--plddt-min=...` | 60 | Strict mean-CA-pLDDT threshold, between 0 and 100 |
| `--fit-all=true\|false` | true | Use all eligible protein chains or explicit selection |
| `--fit-chain=B,C` | none | Selected chains when fit-all is false |

Only `--repulsive-bias` and `--bias-weight` activate the feature; other options
configure it. Boolean values accept `true/false`, `True/False`, and `1/0`.
Bare `--fit-all` and `--bias-restrict` mean true.

With active ReD, unsupported models, multiple GPUs, motif guidance, exponential
or multistep updates, geometric/split schedules, disabled churn, and explicit
custom sigma-max/step-scale settings are rejected. The app does **not** silently
replace its accelerated sampler defaults: explicitly request Euler/Karras.
Ordinary inactive runs retain their previous capabilities.

### Restriction semantics

The reference implementation uses `bias-restrict` to decide whether a finished
sample becomes an active history reference. It is **not** an instantaneous
distance gate that turns the current force off. Rejected samples are retained
for indexing but do not contribute to the force. Admission comparisons use
the **first seed only**, not whichever later reference is closest.

The supplied reference treats masked references as zero RMSD. This port preserves
that admission behavior, including a strict zero cutoff admitting no structures.
Use `--bias-restrict=false` for unrestricted accumulation. The fixed fit/confidence
mask is based on mean CA pLDDT across every sample of the first seed.

## Served and batch inference

The existing standalone front end forwards ReD flags to the native fold.
Served jobs parse them through the same sampler option parser. Each job restores
the server's complete sampler defaults, and history is local to that input/job.
For a server with ReD enabled by default, use `--no-repulsive-bias` or zero weight
on a single-seed job. Per-job history/reset logic has CPU/source checks, but
**end-to-end server/GPU testing remains outstanding**.

This repository supplies native backends. No controls were added to the separate
LocalFold web UI or notebook.

## Validation

### CPU suite — run here and passed

Requires `g++`, Python 3, and NumPy for the optional original-reference comparison.

```bash
# Added by Biomni
# Options, state, sanitizers, source wiring, standalone CPU syntax, shell syntax:
bash af3/tests/run_red_cpu_tests.sh

# Additionally compare against the original uploaded AF3-ReD bias.py:
bash af3/tests/run_red_cpu_tests.sh /path/to/af3_red/src/alphafold3/model/bias.py
```

Results recorded during development:

- Option tests passed in optimized and AddressSanitizer/UndefinedBehaviorSanitizer builds.
- Seven state cases / 311 checks passed in both optimized and sanitized builds.
- Eight CPU parser/source-wiring checks passed.
- Ten reference test methods passed: 37 alignment comparisons, 60 gradient
  comparisons, and new first-seed float32 confidence-mask regressions against
  the supplied reference function bodies evaluated with NumPy replacing `jnp`.
  This is **not JAX backend execution**.
- Maximum absolute gradient difference: `7.07673696e-07`.
- Shared standalone C++ syntax and shell syntax checks passed.

The tests use explicitly synthetic numerical fixtures, not protein prediction
results. Source-wiring tests check guard placement and call sites; they are not
a replacement for compiling or executing the CUDA driver.

### No-weights CUDA harness — supplied, NOT run here

```bash
# Added by Biomni
nvcc -std=c++17 -O2 af3/tests/test_red_cuda.cu -o /tmp/test_red_cuda
/tmp/test_red_cuda
compute-sanitizer --tool memcheck /tmp/test_red_cuda
```

Designed coverage includes multiple samples, runtime dense layouts, mixed
history admission, masks and chain boundaries, rigid transformations, strict
noise cutoff and exact no-history/inactive identity. A missing GPU is a failure,
not a skipped pass. This tests force kernels but not the model or full driver.

### Installed-weight inference regression — supplied, NOT run here

```bash
# Added by Biomni
python3 af3/tests/test_red_inference.py \
  --baseline /path/to/unmodified/cf-af3 \
  --modified ./cf-af3 \
  --job=/path/to/offline-protein-job.json \
  --weights-dir=/path/to/installed-cache \
  --work-dir=/tmp/red-inference-new \
  --steps=200
```

Requires a new/empty work directory, preinstalled compatible AF3 weights and
an offline-compatible job. The script accepts no parameter terms and blocks
the current native curl/wget download paths; it is not a general network sandbox.
Optional `--ccd=/path/components.cif` supplies local components.

It compares one-seed PDB bytes and all parsed confidence fields from the
unmodified binary with modified default, explicitly disabled and zero-weight
runs. Its active three-seed/two-sample check validates outputs, history growth
and consumed reference counts, and force-step launch diagnostics. Counts are
**not measured force norms**; run the numerical CUDA harness too.

## Implementation details and remaining limitations

- `red_math.h`: common CPU/device alignment math and CPU force oracle.
- `red_state.h`: atom/chain selection, first-seed confidence filter, admission,
  CA-only history, per-seed commits.
- `red_cuda.cuh`: independent device allocations and parallel force/update
  kernels outside the captured denoiser graph. Small covariance fits use a
  serial reduction per sample/reference; this is not performance-tuned.
- `red_options.h`: strict CPU-testable parsing and compatibility validation.
- `sampler.cuh`: insertion on noisy coordinates with the reference's signed
  `stepScale * (nextNoise - tHat)` derivative scaling.
- `af3.cu`: optional state, sequential active seed groups and confidence capture.

Intentional safety/implementation differences:

1. At least three selected protein CAs are required; the reference's weaker
   nonempty check is not used. Non-protein atoms named CA are excluded.
2. Oversized smoothing radii are capped to the token range; this avoids the
   reference's oversized-slice failure.
3. History stores CAs only; only CAs enter the reference alignment and
   displacement calculation. Smoothed vectors are broadcast to live atom slots.
4. Like the supplied ReD source, the fit does **not** correct improper rotations
   by determinant sign. This is intentional reference fidelity, not a claim
   that reflection fitting is physically appropriate.
5. Independent CPU/CUDA arithmetic, native random streams and native model
   precision do not imply bitwise/full-trajectory equality to JAX AF3-ReD.
6. Active mode recomputes the trunk for each seed, even when a shallow MSA might
   otherwise permit trunk sharing. No acceleration or memory benchmark is claimed.
7. Homo-multimer chain-permutation ambiguity is unresolved, as in the supplied
   reference. Use caution in interpreting apparent conformational diversity.

**Release gates still open:** compile the full CUDA app; run the no-weight
kernel harness and memory checker; run inactive single-seed equality and active
inference checks; test served-job reset on a GPU; then evaluate structure quality,
confidence and diversity on representative protein targets. No biological
prediction or performance result is claimed by the CPU tests.
