# Known Limitations

This document states known gaps and caveats plainly, for anyone (including
future self) evaluating or citing this work. Per the project's own standing
principle: known gaps are stated plainly here, not papered over in a report
or presentation of results.

## 1. Training maturity

The current checkpoint (`model_best.pt`) is from **epoch 2 of a completed
5-epoch run**, not an early snapshot of a longer schedule. Per-epoch
val_loss: 0.338 -> **0.302** (epoch 2, best) -> 0.322 -> 0.354 -> 0.454.
Epochs 3-5 measurably degraded rather than improving, traced to the
teacher-forcing schedule decaying to 0.3 from step 0 with no learning-rate
scheduler to correct for it (exposure-bias instability -- train_loss rose
alongside val_loss, not the overfitting signature of train_loss falling
while val_loss rises).

A fix (teacher-forcing end raised 0.3 -> 0.6, decay delayed via a 15%
warmup fraction, `ReduceLROnPlateau` added) has been implemented and
smoke-tested, but **not yet validated on a full real training run** as of
this writing. Until that run completes, treat current evaluation numbers
(see below) as a floor, not a ceiling, on what this architecture can do.

## 2. Decoding: repetition loops (partially mitigated)

The decoder's free-running inference used pure greedy argmax decoding with
no repetition or coverage mechanism. This produced exact, cyclical
repetition loops on a meaningful fraction of longer/noisier reads --
confirmed directly by inspecting predicted-sequence output (a ~62-base
motif repeating verbatim, character-for-character) and confirmed as the
root cause by reading the decode loop itself.

A 4x increase in decode budget (64 -> 256 token margin) produced **zero
change** in per-example truncation counts across 7 directly compared
examples -- ruling out "just needs more budget" and pointing at a genuine
decoding-loop trap instead.

**Mitigation applied**: n-gram repetition blocking (n=40 tokens, chosen to
exceed short real bacterial tandem repeats while still catching the
observed ~62-token loop cycle). Result on the same 100-example eval set:
`chunks_without_eos` dropped 36.1% -> 26.0%, but `mean_identity` was
essentially unchanged (0.7342 -> 0.7329). **Conclusion: repetition looping
was a real, partially-corrected contributor to poor free-running quality,
but not the dominant one** -- undertraining (see #1) is the larger factor.

**Not yet validated**: whether n=40 preserves correction quality on
genuinely repetitive genomic regions (e.g. E. coli's rRNA operons, ~7
near-identical multi-kb copies). This is a real risk the blocking
mechanism could introduce -- refusing to reproduce a real repeat that
happens to exceed the block window -- and should be checked explicitly
before this mitigation is treated as safe by default.

## 3. No methylation modeling

Badread-simulated training data does not encode Dam/Dcm-correlated
substitution bias (A<->G transitions at GATC/CCWGG motifs) that real
R10.4.1 sequencing data has. This is a real, currently-unaddressed gap in
the training data's realism, not an oversight to omit from any report.

## 4. Reference genome provenance

The Zymo D6300 benchmark strain reference
(`data/reference/ecoli_zymo_benchmark_strain.fasta`) is strain-confirmed
(NRRL B-1109, RefSeq `GCF_005153645.1`) but the uploaded assembly's
chromosome measures 4,804,267 bp against the canonical `CP039753.1`
record's reported 4,773,399 bp -- a ~0.6% length discrepancy, plausibly
assembly-version drift, **not byte-for-byte verified**. Fine for internal
benchmarking (all three Part B pipelines are scored against the same
file), but if exact reproducibility against the literature matters,
download `CP039753.1` directly from NCBI rather than relying on this
file's provenance.

## 5. Single-organism scope

All training and evaluation to date uses *E. coli* exclusively (K-12
MG1655 for training data, the Zymo NRRL B-1109 strain for benchmarking).
No claim is made or supported yet about generalization to other bacterial
species, other genome sizes/GC content, or anything beyond bacteria.

## 6. Reliance on simulated reads

Training data and Part A evaluation are Badread-simulated throughout --
real sequencing artifacts (real pore noise characteristics, real
methylation bias per #3, real adapter/chimera patterns beyond what Badread
models) are only partially represented. Part B is the first evaluation
against real sequencing reads, and even that is a downsampled,
single-species extraction from a mock community standard, not a clinical
or environmental sample.

## 7. Homopolymer run-length clamping

`RLE_DEFAULT_MAX_RUN_LENGTH = 60` -- homopolymer runs longer than 60 bases
are clamped, not modeled exactly, in the RLE auxiliary channel. Runs this
long are rare but real in bacterial genomes; correction quality on such
runs specifically has not been separately measured.

## 8. Inference latency (CPU)

One real logged data point: a ~24kb read took `latency_ms=155815` (~156
seconds) to correct on CPU during Part A evaluation. No GPU latency
numbers exist yet for this architecture. Throughput claims relative to
HERRO/dorado correct (which explicitly require data-center GPU hardware to
be practical) should wait for real GPU timing, reported alongside exact
hardware, per this project's own reporting standard.

## 9. Evaluation methodology caveats

- **minimap2 identity vs. edlib identity diverge substantially**, even on
  examples with zero decode truncation (mean edlib identity 0.729 vs. mean
  minimap2 identity 0.533 on the trunc_rate==0 subset of the first 100-example
  eval). This reflects a real methodological difference (minimap2's
  seed-chain-extend heuristic is more punishing on locally divergent
  regions than edlib's exact global alignment), not a bug -- but it means
  neither number alone should be quoted as "the" accuracy figure without
  this context.
- Truncation-driven examples' identity/edit-distance numbers are likely
  **pessimistic underestimates** of true correction quality on the
  non-degraded portion of those reads, since a truncated tail drifts/degrades
  rather than cleanly ending.

## 10. Not yet tested

- **Variant preservation under realistic noise.** The existing
  `variant_preservation_test.py` result (1.0000 preservation, 0/150 erased)
  deliberately fed clean, noise-free mutated sequences to isolate whether the
  model reflexively reverts genuine variants. The harder, more
  production-relevant question -- does preservation hold when a genuine
  variant is also buried under realistic Badread noise -- has not yet been
  run.
- Correction quality specifically on repetitive genomic regions (rRNA
  operons, IS elements) post repetition-blocking (see #2).
