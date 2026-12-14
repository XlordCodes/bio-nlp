# bio-nlp: context-driven neural correction of Oxford Nanopore reads

A PyTorch sequence-to-sequence model that takes a raw Oxford Nanopore (ONT)
read and writes a corrected read, plus a FastAPI backend and a React
dashboard that run it in a browser. The interesting part is not that it is
a seq2seq: it is that bacterial read errors are mostly insertions,
deletions and homopolymer length errors, and the architecture is shaped
around those three, down to a second input channel that carries homopolymer
run lengths at single-base resolution. Inference is reference-free; nothing
is aligned against a genome at correction time.

Every number in this file comes from the checkpoint, a file in this
repository, or a command named next to it. Section "Where each number comes
from" collects them.

## What the model does

A request is one nucleotide string. The tokenizer cuts it into overlapping
hexamers, the encoder reads them, the decoder writes a new string one token
at a time, and the tokens are mapped back to bases. The response also
carries the decoder's attention alignment for every chunk, which is what
the dashboard's heatmap draws. There is no reference genome, no alignment
step, and no second read to compare against at inference time; the model
has to know what a plausible bacterial sequence looks like.

## Architecture, and why it looks like this

### Hexamer tokens, one token per base

`config.py` fixes `K = 6`, so the vocabulary is `4 ** 6 = 4096` k-mers plus
4 special tokens (`PAD_IDX=0`, `SOS_IDX=1`, `EOS_IDX=2`, `UNK_IDX=3`),
`VOCAB_SIZE = 4100`. A single base token would carry no local context; a
hexamer token carries five bases of it, which is the scale at which a
sequencing error stops looking like noise and starts looking like a
plausible neighbouring k-mer.

The geometry is chosen so the token count equals the base count. With
`k = 6` the window has no single centre, so the anchor is offset 2 within
the window, padding is deliberately asymmetric (2 bases left, 3 right), and
window 0's anchor lands exactly on base 0. That 1:1 mapping is what lets
the attention heatmap point at a genomic position, and what lets the
run-length channel below line up with the tokens position by position.
Boundaries are padded by edge-replicating the sequence's own first and last
base rather than a placeholder character, which an earlier version used and
which forced every boundary token to `<UNK>`.

### Two encoders in parallel, not one

`model/hybrid_encoder.py` runs a 1D CNN branch (channels 128, 128, 256;
kernels 3, 5, 7) and a 2-layer BiLSTM branch (256 hidden) over the same
256-dim embeddings, then concatenates and projects them to 512 dims.

The split is deliberate: the convolutions at three kernel sizes are a
multi-scale motif detector (a 3-base pattern and a 7-base pattern are
different kinds of evidence), while the BiLSTM reads the longer context on
both sides of a position, which is what disambiguates a deletion from a
real variant. Neither alone covers both.

Both branches keep the sequence length unchanged. The CNN uses stride-1
same-padding convolutions and its pooling, when enabled, also uses stride 1
with same padding, so it smooths locally instead of downsampling. That
choice exists because attention needs one encoder vector per input
position: if the two branches disagreed about length, they could not be
concatenated per timestep without an interpolation step, and the heatmap
would stop mapping to genomic coordinates.

### Bahdanau attention, returned unmodified

`model/cross_attention.py` is additive attention (encoder dim 512, decoder
dim 512, attention dim 256). At each decode step it scores every encoder
position against the decoder state, softmaxes with `<PAD>` masked out, and
returns both the context vector and the alignment row.

Two implementation details matter more than they look. The encoder-side
projection is factored out into `project_encoder_outputs()` because
`W_enc @ h_i` does not depend on the timestep; recomputing it inside the
loop would repeat the same matmul once per decode step, which on a 1024-token
chunk is 1024 times the work for the same answer. And the full
`(batch, decode_steps, input_positions)` alignment matrix is passed up
untouched, so what the dashboard shows is what the network computed, not a
resized or averaged summary of it.

### A separate base-resolution run-length channel

This is the part that makes the design specific to nanopore data.

Stride-1 hexamer tokens make every token inside a homopolymer run look the
same: in `...GGAAAAAATCC...` the A-run produces a series of identical
overlapping windows, and the run's actual length is implicit only in how
many of them appear. But run length is exactly what ONT gets wrong, and it
is exactly what a k-mer vocabulary cannot represent. So `model/rle_decoder.py`
takes a second input, out of band from the token embeddings: for every
source position, the base identity (A, C, G, T, N, pad) and the length of
the homopolymer run that position belongs to, each embedded at 16 dims and
fused into the decoder's input at every step. Runs longer than 60 bases are
clamped (`RLE_DEFAULT_MAX_RUN_LENGTH = 60`) rather than dropped.

The decoder therefore sees two views of the same input: a context-rich but
length-blind k-mer view, and a base-exact but context-poor run-length view.
A correction that needs to change a run from six As to five has the
information to do it.

### Decoding, chunking and stitching

The decoder is an autoregressive LSTMCell (512 hidden) with its input
embedding tied to the encoder's, decoded greedily by argmax.

Long reads are corrected in 1024-token chunks with 256-token overlap
(`config.py`). Each chunk is decoded independently, and because indel
correction changes length, neighbouring chunks do not produce identical
text in their shared overlap. `backend/inference_engine.py` aligns each
pair of adjacent chunk outputs with edlib and splices at the midpoint of
that alignment, so each chunk contributes the half of the overlap nearer
its own centre, where its decoder had the most surrounding context. The
alternative, fixed-index concatenation, drops or duplicates bases at every
seam and compounds along the read.

### Size, and one source of truth for constants

11,660,087 parameters, summed over every tensor in the checkpoint's
`model_state_dict`.

`config.py` holds the constants that `model/`, `data/` and `backend/` must
agree on (vocabulary, special token ids, RLE alphabet, padding geometry,
chunking). Two modules used to define their own copies; they now import
from here so a silent drift between files, two different `PAD_IDX` values
say, cannot happen.

## Running it end to end

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # dev and training: torch, fastapi, edlib, mappy, badread, pytest
# or, to only serve the existing checkpoint:
pip install -r requirements-run.txt      # torch, fastapi, uvicorn, pydantic, edlib
apt-get install minimap2                 # system binary, needed only by the evaluation metrics
uvicorn backend.main:app --port 8000
```

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173, proxies /api/* to :8000 (vite.config.js)
```

Then upload a single-record `.fasta`/`.fa` in the browser, or
`POST /correct` with `{"sequence": "ACGT..."}`. `GET /health` returns
`{status, model_loaded, device}`.

The checkpoint is `checkpoints/model_best.pt` (42,462,475 bytes), tracked in
this repository and force-added past `.gitignore`, which lists
`checkpoints/`. Older clones can recover it with
`git show origin/dev:checkpoints/model_best.pt > checkpoints/model_best.pt`.
`backend/main.py` loads it at startup; if the file is missing it serves a
random-weight model and prints a warning, and `/health` still reports
`model_loaded: true`, so the server log is the only signal there.

Measured on one CPU core: the 6,930 bp sample in `sample_ui_test.fasta`
takes 15.7 s and 17.2 s in two runs (`metrics.latency_ms`). The dashboard
shows the metrics strip, a diff of input against output, the attention
heatmap per chunk, and a codon track that tints codons in whichever of the
three reading frames you pick and counts `TAA`, `TAG`, `TGA` in it. That
count is a hint about where to look, not a gene annotation: the sequence
carries no annotation, so a real gene read in the wrong frame trips it too.

Tests: `python -m pytest tests/` runs 30 unit tests (tokenizer, dataset
chunking, metrics, inference stitching) in about 1.5 s. They check plumbing,
not correction quality.

Training, if you want to reproduce or extend the run:

```bash
python -m data.simulator --reference data/reference/ecoli_k12_mg1655.fasta \
    --output data/training_pairs.jsonl --quantity 50x
python -m training.train --train-data data/training_pairs.jsonl --epochs 20
python -m training.evaluate --checkpoint checkpoints/model_best.pt \
    --validation-data data/validation_pairs.jsonl --output-dir evaluation_output
```

`training/train.py` also writes resumable state (`*.training_state.pt`:
model, optimizer, AMP scaler, LR scheduler, epoch, step, best val loss).

Repository map:

```
config.py                    shared constants (vocab, RLE, chunking, training defaults)
requirements.txt             dev and training environment (pinned)
requirements-run.txt         serving only
model/                       encoder, attention, RLE decoder, top-level model
data/                        reference genomes, Badread simulator, tokenizer, dataset
training/                    train loop, evaluate, metrics, variant-preservation test
backend/                     FastAPI app, inference engine, schemas
frontend/                    React + Tailwind dashboard (Vite)
tests/                       fast unit tests
docs/                        BENCHMARKING.md, EXPERIMENTS.md, LIMITATIONS.md, CTC proposal
evaluation_output*/          committed evaluation runs (FASTA dumps and summaries)
checkpoints/model_best.pt    the trained checkpoint
sample_ui_test.fasta         6,930 bp clean K-12 excerpt used to exercise the UI
```

## Current state and next phase

The checkpoint is trained but undertrained. It stores `model_state_dict`
and `model_config` and nothing else: no epoch, no validation loss, no
optimizer state. What the file does show is that training happened, since
all three BatchNorm layers carry `num_batches_tracked = 51,308`, a counter
that only advances in training mode. The training organism is recorded
(*E. coli* K-12 MG1655 through Badread v0.4.2, `data/simulator.py`); the
dataset behind this checkpoint (coverage, seed, read count, epochs) is
recorded nowhere, and `docs/EXPERIMENTS.md`'s claim that it is epoch 2 of a
5-epoch run cannot be checked against the file.

What it measures today, all against clean ground truth:

| measurement | value | source |
| --- | --- | --- |
| committed 100-read eval, output identity | 0.7342 | `evaluation_output/evaluation_summary.json` |
| the same reads' noisy input, same formula | 0.9477 | recomputed from `evaluation_output/evaluation_outputs.fasta` |
| reads where output beats input | 0 of 100 | same recomputation |
| fresh 6-read eval, output identity | 0.8368 | `training.evaluate`, pairs from `data/simulator.py` |
| those 6 reads' input identity | 0.9446 | same pairs |
| chunks that never emit `<EOS>` | 0.3607 committed, 0.2903 fresh | both summaries |
| frame preserved | 0.36 committed, 1 of 6 fresh | both summaries |
| app run on the 6,930 bp sample | 6,310 bp out, 807 edits, 671 of them deletions | `POST /correct/file` |

Read that table for what it is: the model rewrites reads in a plausible
bacterial style, but it does not yet beat the noisy input it was given, and
on clean input it deletes bases that were not errors. It is not at the
stage where an accuracy figure can be quoted as a result.

One number that gets asked about: the dashboard's "similarity to input" tile.
It is `1 - edit_distance / input_length` (`frontend/src/App.jsx`,
`MetricsStrip`), so on the clean 6,930 bp sample it reads 88.4%, which
means the model changed 11.6% of a sequence that was already correct. It
measures how much the output moved, not how right it is.

Next phase, in the order I would do it:

1. **Retrain with a recorded configuration**, using the schedule fix already
   in `config.py` and `docs/EXPERIMENTS.md` (teacher-forcing end 0.6, 15%
   warmup, `ReduceLROnPlateau`) and writing the dataset parameters and epoch
   count into the checkpoint so the next reader does not have to guess.
2. **Make the input baseline part of every evaluation.** `training/evaluate.py`
   already has the noisy and clean sequences in hand; reporting input
   identity next to output identity, and a count of reads where the output
   beat the input, turns this table into a signal that cannot be misread.
3. **Chase the deletion bias.** 671 deletions against 51 insertions on
   clean input says the decoder is biased toward dropping bases, which is a
   decoding or loss-weighting question, not a capacity question.
4. **Settle the chunk-size mismatch.** `training/train.py` defaults to 512-token
   chunks, inference defaults to 1024 with 256 overlap, and nothing records
   which this checkpoint saw. Train and serve at the same geometry.
5. **Termination and repetition.** 29 to 36% of chunks never emit `<EOS>`,
   and `docs/EXPERIMENTS.md` entries 3 to 6 document greedy repetition
   loops plus an n-gram blocking mitigation that cut the rate to 26.0% with
   identity flat. Validate that blocking on genuinely repetitive regions
   (rRNA operons) before trusting it.
6. **Variant preservation under noise.** The existing test feeds clean
   mutated sequences; the question that matters is whether a real variant
   survives when it is also buried in sequencing noise.
7. **Then widen the data.** One organism, simulated reads, no methylation
   bias, RLE clamped at 60 bases. `docs/LIMITATIONS.md` covers these.

## Where each number comes from

| number | source |
| --- | --- |
| 11,660,087 parameters | sum over `model_state_dict` in `checkpoints/model_best.pt` |
| `num_batches_tracked` 51,308 | same checkpoint, 3 BatchNorm layers |
| 0.7342 / 0.4409 / 0.3607 / 0.36 | `evaluation_output/evaluation_summary.json` |
| 0.9477 input identity, 0 of 100 | inputs in `evaluation_output/evaluation_outputs.fasta`, scored with `training/metrics.py`'s identity formula |
| 0.8368 / 0.5685 / 0.2903 / 1 of 6 | `python -m training.evaluate` on 6 pairs generated with `data/simulator.py` (K-12 bases 1,000,000 to 1,030,000, `--quantity 10x --seed 7`) |
| 0.9446 input identity on those 6 | the same pairs, same formula |
| 88.4%, 807 edits, 6,310 bp | `POST /correct/file` with `sample_ui_test.fasta` against this checkpoint |
| 15.7 s / 17.2 s | `metrics.latency_ms` from those runs |
| 30 tests | `python -m pytest tests/` |

## Design notes worth knowing before modifying anything

- `data/dataset.py` chunks long reads at real alignment breakpoints, not
  fixed character offsets, because noisy and clean sequences drift out of
  index alignment after any indel.
- edlib's query/target CIGAR convention caused a real bug here (`I` marks a
  base in the query but not the target); `tests/test_metrics.py` and
  `tests/test_inference_engine.py` guard it.
- `backend/main.py` runs the model in a threadpool so a long read does not
  block the event loop.
