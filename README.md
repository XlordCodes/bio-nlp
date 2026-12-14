# bio-nlp: neural correction of Oxford Nanopore reads

A PyTorch sequence-to-sequence model that takes a raw Oxford Nanopore (ONT)
read and emits a rewritten read, plus a FastAPI backend and a React
dashboard that run it in a browser. DNA is tokenized as overlapping
hexamers, a CNN + BiLSTM encoder reads the tokens, a Bahdanau-attention
LSTMCell decoder writes the output, and a second, base-resolution
run-length channel tells the decoder about homopolymer runs that hexamer
tokens cannot represent. Inference is reference-free: nothing is aligned
against a genome.

Everything in this README is a number or claim produced by this
repository's code, a run recorded here, or a file named next to it. Where
the repository does not record something, that is stated as a gap.

## Status, stated plainly

There is a trained checkpoint at `checkpoints/model_best.pt` (42,462,475
bytes) and the app runs it end to end. The weights are the product of real
training: all three BatchNorm layers in the checkpoint carry
`num_batches_tracked = 51,308`, a counter that only advances while the
network is in training mode, so the model saw 51,308 training batches
(read from `model_state_dict` in the checkpoint).

The checkpoint does not yet improve reads. On the repository's own
committed evaluation of 100 simulated reads (`evaluation_output/`), the
noisy input scores 0.9477 mean identity against the clean reference, and
the model's output scores 0.7342 (`evaluation_output/evaluation_summary.json`).
Scored the same way on both sides, the output beats the input on 0 of
those 100 reads. Section "Evaluation" has the commands and the numbers;
section "Known limitations" says what that implies.

An earlier version of this README said no training run had been performed
and that no identity numbers should be quoted. That was wrong: the
checkpoint exists and was trained. The rest of the old README (module map,
setup, design notes) was accurate and is kept below.

## What the model is

- **Tokenizer** (`data/tokenizer.py`, `config.py`): overlapping hexamers,
  `K = 6`, `4 ** 6 = 4096` k-mer ids plus 4 special tokens
  (`PAD_IDX=0`, `SOS_IDX=1`, `EOS_IDX=2`, `UNK_IDX=3`), `VOCAB_SIZE = 4100`.
  Boundary padding is 2 bases left and 3 right, edge-replicated, so the
  token count equals the base count and window 0's anchor lands on base 0.
- **Encoder** (`model/hybrid_encoder.py`): two branches at 256-dim
  embeddings, a stride-1 CNN (channels 128, 128, 256; kernels 3, 5, 7;
  same-padding so length is preserved) and a 2-layer BiLSTM with 256
  hidden units, fused by concatenation and a linear layer to 512 dims.
- **Attention** (`model/cross_attention.py`): additive (Bahdanau), encoder
  dim 512, decoder dim 512, attention dim 256. The alignment row for every
  decode step is returned untouched, which is what the dashboard's
  attention heatmap draws.
- **Decoder** (`model/rle_decoder.py`): LSTMCell with 512 hidden units,
  autoregressive, greedy argmax, embedding tied to the encoder's.
- **RLE channel**: for each source position, the base identity (A, C, G, T,
  N, pad) and its homopolymer run length, embedded at 16 + 16 dims and
  fused into the decoder input. Runs longer than 60 bases are clamped
  (`RLE_DEFAULT_MAX_RUN_LENGTH = 60`).
- **Size**: 11,660,087 parameters, summed over every tensor in the
  checkpoint's `model_state_dict`.

The checkpoint stores `{"model_state_dict": ..., "model_config":
SequenceTranslationConfig(...)}` and nothing else: no optimizer state, no
epoch number, no validation loss. `backend/inference_engine.py`'s
`load_from_checkpoint()` rebuilds the model from the stored config, so the
architecture travels with the weights.

## The checkpoint

- Path: `checkpoints/model_best.pt`, tracked in this repository (it was
  force-added because `.gitignore` lists `checkpoints/`, so it does not
  show up in `git status`). It is also on the `dev` branch.
- If you have an older clone without it:
  `git show origin/dev:checkpoints/model_best.pt > checkpoints/model_best.pt`.
- `backend/main.py` loads it at startup from
  `config.DEFAULT_MODEL_CHECKPOINT_PATH`. If the file is missing, the
  backend serves a freshly initialized, random-weight model and prints a
  loud warning; `/health` still reports `model_loaded: true`, so the
  warning in the server log is the only signal that the weights are
  meaningless.
- Written only by `backend/inference_engine.save_checkpoint()`, which
  `training/train.py` calls. Training also writes resumable state
  (`*.training_state.pt`: model, optimizer, AMP scaler, LR scheduler,
  epoch, step, best val loss) via `save_training_state()`.

## Training data, and what is not recorded

The pipeline that produces training pairs is in the repository and is
reproducible: `data/simulator.py` runs Badread (`v0.4.2`, pinned in
`requirements.txt`) to simulate noisy ONT reads from a reference, aligns
them back with `mappy`, and writes `(noisy, clean, breakpoints)` records to
JSONL. The default reference is
`data/reference/ecoli_k12_mg1655.fasta`, *E. coli* K-12 MG1655
(NC_000913.3), so the training organism is *E. coli* K-12.

What is **not** recorded in the repository is the dataset that produced
this particular checkpoint: no coverage, seed, read count, chunk size,
batch size or epoch count is stored anywhere, and the checkpoint itself
carries no run metadata. `docs/EXPERIMENTS.md` and
`docs/LIMITATIONS.md` claim the checkpoint is epoch 2 of a completed
5-epoch run and quote per-epoch validation losses, but those numbers
cannot be checked against the checkpoint, which does not store them. Treat
them as the authors' notes, not as a property of this file.

One code-level inconsistency worth knowing before retraining:
`training/train.py` defaults to `--chunk-size 512`, while inference
defaults to `DEFAULT_INFERENCE_CHUNK_SIZE = 1024` tokens with
`DEFAULT_INFERENCE_CHUNK_OVERLAP = 256`. A model trained with defaults is
therefore run at twice the chunk length it was trained on. Whether that
matters here has not been measured.

## Evaluation

The repository's evaluation entry point is `training/evaluate.py`. It runs
the real production path (`InferenceEngine.correct_sequence()`, so the
same chunking and edlib stitching a request goes through), free-running
with no teacher forcing, against `(noisy, clean)` pairs, and writes
`evaluation_outputs.fasta` plus `evaluation_summary.json`:

```bash
python -m training.evaluate --checkpoint checkpoints/model_best.pt \
    --validation-data data/validation_pairs.jsonl --output-dir evaluation_output
```

`identity` is computed by `training/metrics.py` as matching columns divided
by aligned columns of an edlib Needleman-Wunsch alignment between predicted
and clean reference. `minimap2_mean_identity` is a separate check that
shells out to the real `minimap2` binary, so the two identity figures use
different alignment algorithms and are not interchangeable.

### The committed run (`evaluation_output/`, 100 reads)

From `evaluation_output/evaluation_summary.json`:

| metric | value |
| --- | --- |
| `mean_identity` (edlib, vs clean truth) | 0.7342 |
| `mean_edit_distance` | 4193.39 |
| `fraction_frame_preserved` | 0.36 |
| `mean_frame_intact_fraction` | 0.3371 |
| `total_chunks` / `without EOS` | 2013 / 726 |
| `fraction_chunks_without_eos` | 0.3607 |
| `minimap2_mean_identity` / `coverage` | 0.4409 / 0.9767 |

The same directory's FASTA dump also contains each read's noisy input. I
scored those inputs against their clean references with the same identity
formula: **0.9477 mean** (min 0.8474, max 0.9863). So on this set the
correction makes every read worse, on average by about 21 identity points.

### A fresh run on a new held-out set (6 reads)

To check that the committed numbers are not an artifact of one dataset, I
generated new pairs with the repository's own simulator, from a 30 kb
excerpt of the K-12 reference (bases 1,000,000 to 1,030,000), `--quantity
10x --seed 7`, which produced 22 pairs. Then:

```bash
python -m training.evaluate --checkpoint checkpoints/model_best.pt \
    --validation-data /tmp/val_subset_a.jsonl --output-dir /tmp/eval_a
```

on the 6 shortest pairs (370 to 7,627 bp):

| metric | value |
| --- | --- |
| `mean_identity` (edlib, vs clean truth) | 0.8368 |
| `minimap2_mean_identity` / `coverage` | 0.5685 / 0.9392 |
| `fraction_frame_preserved` | 0.1667 (1 of 6) |
| `fraction_chunks_without_eos` | 0.2903 |
| input identity vs truth, same 6 pairs | 0.9446 |

Same conclusion on new data: the input is closer to the truth than the
output, on a shorter and easier set of reads than the committed 100.

### The single sample run behind the 88.4% figure

`sample_ui_test.fasta` is a 6,930 bp excerpt, identical to the first 6,930
bp of the K-12 reference, so it is a clean reference sequence, not a noisy
read. Pushing it through the running app (FastAPI `TestClient`, real
checkpoint, `POST /correct/file`) produced:

```
input_length 6930   corrected_length 6310   chunks 9   chunks_without_eos 0
edit_distance 807   substitutions 85   insertions 51   deletions 671
```

The dashboard's "identity vs input" tile shows `1 - edit_distance /
input_length` = **88.4%** (`frontend/src/App.jsx`, `MetricsStrip`). Scored
against the clean reference it was 88.35%, the same 807 edits, because the
input was already clean.

That is one read, on clean input, with a metric that measures how much the
model rewrote its input. It is not a benchmark, not an accuracy figure,
and not evidence the model corrects anything: the 671 deletions are bases
the model removed from a sequence that had none to remove.

## Running the app end to end

Python side (the model and API):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # dev: torch, fastapi, edlib, mappy, badread, pytest
# or, to only serve the existing checkpoint:
pip install -r requirements-run.txt      # torch, fastapi, pydantic, edlib
apt-get install minimap2                 # system binary, needed only for evaluation metrics
uvicorn backend.main:app --port 8000
```

Browser side:

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173, proxies /api/* to :8000 (vite.config.js)
```

Then drop a single-record `.fasta`/`.fa` file into the upload panel, or
`POST /correct` with `{"sequence": "ACGT..."}`. `GET /health` returns
`{status, model_loaded, device}`.

Measured on one CPU core, this machine: the 6,930 bp sample took 15.7 s and
17.2 s in two runs (`metrics.latency_ms`), and the API returns one
attention matrix per chunk for the heatmap.

## What the dashboard shows

- **Metrics strip** (`App.jsx`): identity vs input (`1 - edit_distance /
  input_length`), edit distance, substitutions, insertions, deletions,
  chunk count, latency. All of these compare the output to the *submitted*
  sequence, because a real request has no ground truth. The "identity"
  tile therefore reports how much the model changed the read, which is why
  it reads 88.4% on clean input.
- **Diff viewer and attention heatmap**: per-chunk alignment matrix
  returned by the model, drawn as-is.
- **Codon track** (`CodonTrack.jsx`): tints codons in whichever of the
  three reading frames you select and, when it finds `TAA`, `TAG` or
  `TGA`, prints "N premature stop codon(s) in this frame, likely an
  uncorrected frameshift". It is a count over the frame you picked, on a
  sequence that carries no gene annotation, so a real gene read in the
  wrong frame, or a stop in a non-coding stretch, will also trigger it.
  Read it as a hint about where to look, not as a diagnosis.

## Known limitations

1. **It degrades reads today.** Input 0.9477 vs output 0.7342 mean
   identity on the committed 100-read evaluation; output better than input
   on 0 of 100. The model deletes far more than it inserts (671 deletions
   against 51 insertions on a clean 6,930 bp input).
2. **Undertraining, and a training schedule that was never re-validated.**
   `docs/EXPERIMENTS.md` records train and validation loss rising together
   from epoch 3 of a 5-epoch run (val loss 0.302 at epoch 2, 0.454 at
   epoch 5) and a fix (teacher-forcing end 0.3 to 0.6, 15% warmup,
   `ReduceLROnPlateau`) that was smoke-tested but, per the same document,
   never run at full scale. Those per-epoch numbers are not stored in the
   checkpoint.
3. **Greedy decoding repeats.** `rle_decoder.py` decodes by argmax with no
   sampling. `docs/EXPERIMENTS.md` entries 3 to 6 record exact cyclical
   repetition of a ~62-base motif, a 4x larger decode budget changing
   nothing, and an n-gram blocking mitigation (n=40) that cut
   chunks-without-EOS from 36.1% to 26.0% with identity flat (0.7342 to
   0.7329). This checkpoint still leaves 29.0% of chunks without `<EOS>`
   on the fresh 6-read run.
4. **Frame preservation is poor.** `fraction_frame_preserved` is 0.36 on
   the committed run and 1 of 6 on the fresh run: most outputs cannot be
   translated in frame against the truth.
5. **Two identity metrics that disagree.** On the committed set edlib
   identity is 0.7342 while minimap2 identity is 0.4409, and
   `docs/LIMITATIONS.md` records that on examples with zero truncation the
   gap is still about 0.20. Exact global alignment and seed-chain-extend
   heuristics punish different things. Neither number alone is "the"
   accuracy.
6. **One organism, simulated reads.** Training and evaluation are *E. coli*
   only, and evaluation reads are Badread simulations; `docs/LIMITATIONS.md`
   documents that Badread does not model Dam/Dcm methylation bias present
   in real R10.4.1 data.
7. **Homopolymer runs over 60 bases are clamped** in the RLE channel, not
   modeled.
8. **CPU latency.** About 16 s for 6.9 kb on one core here; no GPU numbers
   exist in the repository.
9. **The checkpoint is a 42 MB binary in git.** It is force-added past
   `.gitignore`. Any retrain overwrites it as an ignored file unless you
   `git add -f` again.

## Tests

```bash
python -m pytest tests/
```

30 tests, all passing in 1.47 s on this machine. They cover the tokenizer,
dataset chunking, metrics and the inference engine's stitching, at unit
scale; they do not test correction quality, and a passing suite says
nothing about whether the model works.

## Repository layout

```
config.py                    shared constants (vocab, RLE, chunking, training defaults)
requirements.txt             dev + training environment (pinned)
requirements-run.txt         serving only: torch, fastapi, uvicorn, pydantic, edlib
model/                       encoder, attention, RLE decoder, top-level model
data/                        reference genomes, Badread simulator, tokenizer, dataset
training/                    train loop, evaluate, metrics, variant-preservation test
backend/                     FastAPI app, inference engine (chunking, stitching, metrics), schemas
frontend/                    React + Tailwind dashboard (Vite)
tests/                       fast unit tests
docs/                        BENCHMARKING.md, EXPERIMENTS.md, LIMITATIONS.md, CTC proposal
evaluation_output*/          committed evaluation runs (FASTA dumps + summaries)
checkpoints/model_best.pt    the trained checkpoint
sample_ui_test.fasta         6,930 bp clean K-12 excerpt used to exercise the UI
```

## Where each number comes from

| number | source |
| --- | --- |
| 11,660,087 parameters | sum over `model_state_dict` in `checkpoints/model_best.pt` |
| `num_batches_tracked` 51,308 | same checkpoint, 3 BatchNorm layers |
| 0.7342 / 0.4409 / 0.3607 | `evaluation_output/evaluation_summary.json` |
| 0.9477 input identity | inputs in `evaluation_output/evaluation_outputs.fasta`, scored with `training/metrics.py`'s identity formula |
| 0.8368 / 0.5685 / 0.2903 / 1 of 6 | `training.evaluate` on 6 pairs generated with `data/simulator.py` (K-12 1,000,000-1,030,000, 10x, seed 7) |
| 88.4% / 807 edits / 6310 bp | `POST /correct/file` with `sample_ui_test.fasta` against this checkpoint |
| 30 tests passing | `python -m pytest tests/` |

## Design notes worth knowing before modifying anything

- `config.py` is the single source of truth for shared constants; modules
  import from it rather than redefining them, to prevent silent drift.
- `data/tokenizer.py` pads sequence boundaries by edge-replicating the
  first and last base instead of a placeholder character, which was tried
  and made every boundary token `<UNK>`.
- `data/dataset.py` chunks long reads at real alignment breakpoints, not
  fixed character offsets, because noisy and clean sequences drift out of
  index alignment after any indel.
- `backend/inference_engine.py` stitches overlapping chunk outputs by
  edlib alignment at each seam, splitting at the alignment midpoint so each
  chunk contributes the half of its overlap nearer its own decoding centre.
- edlib's query/target CIGAR convention caused a real bug in this project;
  `tests/test_metrics.py` and `tests/test_inference_engine.py` guard it.
