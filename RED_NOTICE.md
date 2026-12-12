<!-- Added by Biomni -->
# AF3-ReD attribution and licensing notice

This distribution adds an **experimental native C++/CUDA port** of AF3-ReD's
repulsive-bias sampling feature to the user-supplied ColabFold-CUDA source.
New code files and changed code blocks are labeled `Added by Biomni` at the
user's request. That label identifies the changes; **it does not replace the
original authors' attribution or license**.

## Original work

AF3-ReD is by **Jun Ohnuki and Kei-ichi Okazaki**. The supplied AF3-ReD README
identifies the associated work as:

> Enhanced Sampling of Protein Conformations in AlphaFold3 with Repulsive Bias
> in the Diffusion Generative Model. JACS Au (2026).
> DOI: 10.1021/jacsau.6c00596.

The reference used for this implementation is the user's uploaded
`af3_red-main(2).zip`, especially:

- `src/alphafold3/model/bias.py`
- `src/alphafold3/model/network/diffusion_head.py`
- `run_alphafold.py`

SHA256 of the reference `bias.py`:
`a3f334749fb49a1be56968410b999357e6ececeabd5e8add82bb6ccd11f9de46`.

The mathematical/history port in `af3/src/red_math.h`,
`af3/src/red_state.h`, and `af3/src/red_cuda.cuh` adapts that work.
These files are provided under **Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International**. The complete original
license text is retained in `RED_LICENSE`. Changes include the C++/CUDA
implementation, CA-only history storage, independent device buffers, numerical
guardrails, and integration into ColabFold-CUDA.

Original integration-only code and tests retain this repository's own license
where applicable; they do not remove any obligations arising from the ReD
adaptations. Other upstream source keeps its existing notices and license.
Do not assume that the root repository's permissive notice relicenses the ReD
derivative files. Review attribution, non-commercial and share-alike obligations
for your proposed use and redistribution.

## Model parameters and outputs

No model parameters are included in the added feature or patch. AF3 parameter
and output terms are separate from the source-code licenses and remain
applicable. This implementation does not grant access to parameters or expand
their permitted uses. The normal upstream weight-fetching behavior is retained,
but users must obtain and use parameters in compliance with their terms.

## Validation status

The current standalone v2 CPU regression suites and CUDA synthetic bias and
sampler suites passed, including NVIDIA Compute Sanitizer memory checks.
Real AF3 inference, CRBN comparison and prediction-level vanilla parity have
**not** been established. See the v2 validation ledger for the full application
build outcome. This is not an official AF3-ReD or ColabFold release and makes no
claim of endorsed equivalence, biological accuracy or performance.

## Compatibility additions

`red_compat_sampler.h` and `red_compat_sampler.cuh` adapt the supplied AF3
diffusion sampling mathematics under CC BY-NC-SA 4.0, with the AF3-ReD
attribution above. New independent numerical tests retain their individual
file notices.

`red_compat_rng.h` includes separately attributed Apache-2.0 algorithms from
JAX 0.9.1, Haiku 0.0.16 and OpenXLA. The source pins, hashes, default key-mode
assumptions and known-answer vectors are recorded in `RED_COMPAT_PROVENANCE.md`.
The Apache-2.0 license text is retained in `RED_COMPAT_APACHE_LICENSE`.
No runtime dependencies on those frameworks are introduced. Read the
individual file notices; the PRNG's Apache license does not relicense the
CC BY-NC-SA mathematical sampling adaptations.
