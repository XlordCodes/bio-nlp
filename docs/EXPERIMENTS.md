# Experiment & Decision Log

Chronological record of diagnostic investigations run against the Stage 0
checkpoint: what was hypothesized, what was actually run, what the result
was, and what changed as a result. Kept so reasoning doesn't have to be
reconstructed from memory later -- for a thesis defense, a paper's methods
section, or just future us.

Entries are numbered in the order they happened, not dated, since they
span an investigation rather than discrete calendar sessions.

---

## Entry 1 -- Baseline Part A evaluation (epoch-2 checkpoint, margin=64)

**Method**: `training.evaluate` on 100 held-out pairs (`--seed 999`,
deterministic), default `decode_length_margin=64`.

**Result**:
- `mean_identity` (edlib): 0.7342
- `fraction_chunks_without_eos`: 0.3607
- `fraction_examples_with_any_truncation`: 0.94
- `minimap2_mean_identity`: 0.4409, `minimap2_mean_coverage`: 0.9767
- Variant preservation (separate run, clean input, no noise):
  146 PRESERVED / 0 ERASED / 0 OTHER / 4 UNALIGNED -> rate 1.0000

**Note**: `mean_identity` matching the transfer doc's previously-recorded
figure to four decimal places on a freshly-regenerated seed-999 dataset
confirmed this checkpoint is genuinely the epoch-2 checkpoint referenced
earlier (the notebook hardcodes `--seed 999`, so the eval set regenerates
identically every session).

---

## Entry 2 -- Investigating the edlib/minimap2 identity gap

**Hypothesis**: the ~0.29 gap between edlib mean_identity (0.734) and
minimap2 mean_identity (0.441) might be explained by decode truncation
alone.

**Method**: pulled `chunks_without_eos` truncation rate, edlib identity,
and minimap2 identity per-example from `evaluation_summary.json`; computed
correlation across all 100 examples, and isolated the trunc_rate==0 subset.

**Result**:
- `corr(trunc_rate, mm2_identity) = -0.304`
- `corr(trunc_rate, edlib-mm2 gap) = 0.354`
- On the 6 examples with trunc_rate==0: mean edlib identity 0.729, mean
  minimap2 identity 0.533 -- a ~0.20 gap that exists even with **zero**
  truncation.

**Conclusion**: truncation is a real but modest contributor (r^2 ~ 0.09-0.13,
explaining a minority of the variance). The larger, baseline gap is
methodological -- edlib's exact global (NW) alignment vs. minimap2's
seed-chain-extend heuristic, which is more punishing on locally divergent
regions. **Neither metric should be quoted alone without this context.**

---

## Entry 3 -- Decode-budget experiment (margin 64 vs. 256)

**Hypothesis**: chunks failing to emit `<EOS>` are running out of decode
budget right as they'd otherwise finish; a larger budget should let more of
them terminate.

**Method**: patched `training.evaluate` to expose `--decode-length-margin`
on the CLI (previously hardcoded via `config.py`). Reran the same 100-example
set at margin=256 (4x default).

**Result**: run was interrupted by a WSL/sleep-related process kill at
94/100 examples. Partial data available: 7 examples directly comparable
between the margin=64 and margin=256 logs.

| example | chunks_without_eos @ margin=64 | @ margin=256 |
|---|---|---|
| 1 | 5/11 | 5/11 |
| 2 | 21/31 | 21/31 |
| 3 | 16/47 | 16/47 |
| 4 | 18/68 | 18/68 |
| 5 | 10/27 | 10/27 |
| 6 | 8/28 | 8/28 |
| 7 | 8/28 | 8/28 |

**Conclusion**: **identical truncation counts across a 4x budget increase,
on all 7 comparable examples.** Hypothesis rejected -- this is not a
budget-exhaustion problem. Pointed toward a decoding-loop trap instead
(more budget just buys more cycles of the same loop, not eventual exit).

---

## Entry 4 -- Direct inspection of a non-terminating chunk's output

**Method**: pulled `example_1_predicted` from the margin=256 FASTA dump
and inspected the tail directly (both margin runs, same example).

**Result**: exact, character-for-character cyclical repetition of a
~62-base motif (`GAACGCCATTGCAAACAGGTGGCGAGACCCGCTGGCAGAGCTTTCCGTTCC
GGCGATTCATG...`), repeating verbatim across both margin settings.

**Conclusion**: confirmed a genuine repetition loop, not gradual sequence
drift. This also retroactively explains Entry 3's identical counts: once a
greedy decoder enters a locally-stable repetition cycle, more budget only
buys more repeats, not an exit.

---

## Entry 5 -- Root-cause code audit

**Method**: read `rle_decoder.py`'s free-running decode loop directly.

**Result**: pure greedy argmax (`step_pred = step_logits.argmax(dim=-1)`)
every step, with no n-gram blocking, coverage penalty, or any other
anti-repetition mechanism anywhere in the loop.

**Conclusion**: root cause confirmed at the code level, consistent with
Entries 3-4's empirical evidence. This is a well-documented, generic
failure mode of greedy autoregressive decoding, not specific to this
architecture.

---

## Entry 6 -- Repetition-blocking mitigation

**Method**: implemented n-gram repetition blocking in the free-running
decode path (inference-only; teacher-forced training path untouched).
`n=40` tokens chosen deliberately above typical short bacterial tandem
repeats but below the observed ~62-token loop cycle length. Reran the full
100-example Part A eval at the original default margin (64) with this
patch, wrapped in `tmux` + `tee` logging after Entry 3's interruption.

**Result**:
| metric | before | after |
|---|---|---|
| `fraction_chunks_without_eos` | 0.361 | 0.260 |
| `mean_identity` (edlib) | 0.7342 | 0.7329 |
| `minimap2_mean_identity` | 0.4409 | 0.4584 |
| `mean_frame_intact_fraction` | 0.3371 | 0.3404 |

**Conclusion**: real, partial improvement in termination behavior;
negligible movement in overall correction quality. **Repetition looping
was a real contributor but not the dominant cause of poor free-running
performance** -- reallocated investigation toward training itself.
Validation against genuinely repetitive genomic regions (rRNA operons)
still outstanding -- see `LIMITATIONS.md` #2.

---

## Entry 7 -- Full training-run loss curve analysis

**Trigger**: learned the epoch-2 checkpoint was the best of a **completed**
5-epoch run, not an early snapshot of a longer schedule -- meaning "just
train longer the same way" had already been tried, within this exact run,
and made things worse.

**Method**: reviewed the real per-epoch train_loss/val_loss log alongside
the teacher-forcing schedule.

| epoch | train_loss | val_loss | teacher_forcing_ratio (end of epoch) |
|---|---|---|---|
| 1 | 0.545 | 0.338 | ~0.86 |
| 2 | 0.531 | **0.302** (best) | ~0.72 |
| 3 | 0.635 | 0.322 | ~0.58 |
| 4 | 0.856 | 0.354 | 0.41 |
| 5 | 1.181 | 0.454 | 0.30 |

**Conclusion**: train_loss and val_loss rise together from epoch 3 onward
-- not the overfitting signature (train falling, val rising), but
consistent with exposure-bias instability tracking the teacher-forcing
ratio's decay. Compounded by a constant learning rate with no scheduler,
so nothing corrected course once the loss landscape started worsening.

---

## Entry 8 -- Training schedule fix

**Changes made** (`config.py`, `train.py`):
- `DEFAULT_TEACHER_FORCING_END`: 0.3 -> 0.6 (less reliance on the model's
  own rough predictions as training input)
- Added `DEFAULT_TEACHER_FORCING_WARMUP_FRACTION = 0.15` (decay doesn't
  begin until 15% of total steps have elapsed; first ~epoch trains at full
  teacher forcing)
- Added `ReduceLROnPlateau` (`factor=0.5`, `patience=1`, `min_lr=1e-5`) --
  patience deliberately short given only 5 total epochs

**Verification**: local smoke test (`python -m training.train`, no args)
run post-patch -- 6 tiny epochs, loss decreased monotonically
(8.0582 -> 4.2770), all sanity assertions passed.

**Status**: patched and smoke-tested; **not yet validated on a full real
5-epoch run** as of this entry.

---

## Entry 9 -- Closing the scheduler resume-state gap

**Trigger**: the LR-scheduler fix (Entry 8) introduced a new object
(`ReduceLROnPlateau`) whose state wasn't covered by the existing
`save_training_state`/`load_training_state` resume mechanism, which
already handled model, optimizer, and AMP scaler state.

**Method**: extended `save_training_state`/`load_training_state` to
optionally persist/restore `scheduler.state_dict()`, mirroring the
existing `scaler` parameter pattern exactly. Added a new round-trip sanity
test to `inference_engine.py`'s `__main__` block that deliberately drives
the scheduler through a real LR reduction (not just a fresh default state)
before saving, then verifies a freshly-constructed scheduler object
matches after loading -- a trivial round-trip test would pass even if the
restore silently did nothing.

**Result**: `python -m backend.inference_engine` -- all 6 sanity checks
passed, including the new training-state round trip.

**Status**: closed. Resume is now fully correct across an interrupted
session: LR value, bad-epoch counter, and cooldown state all survive.

---

## Open items / next entries

- Full 5-epoch retrain with Entry 8's fixed schedule (pending: GPU access).
- Re-run Part A evaluation against the retrained checkpoint; compare
  directly against Entry 1 and Entry 6's numbers.
- Noise-added variant preservation test (see `LIMITATIONS.md` #10) --
  designed, not yet implemented.
- Repetition-blocking validation against rRNA operon regions specifically.
