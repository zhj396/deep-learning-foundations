# Data Prep: OPUS Corpus → Shared pt/en BPE Vocabulary

CPU-only pipeline that turns a raw OPUS parallel corpus into the cleaned splits and a shared
pt/en SentencePiece vocabulary for training.

```
OPUS zip (moses en-pt)          data/<corpus>/raw/            data/<corpus>/vocab/
┌────────────────────┐  extract ┌──────────────┐  clean+split ┌───────────────────────┐
│ prepare.py         │────────> │ *.en-pt.en   │────────────> │ train/valid/test.en   │
│  download (urllib) │          │ *.en-pt.pt   │              │ train/valid/test.pt   │
│  lid.176.bin (126MB│          └──────────────┘              │ train.merged          │
│  sha256-verified)  │                                        │ spm_en_pt.model/.vocab│
└────────────────────┘                                        └───────────────────────┘
```

## Corpora (`--dataset`)

| Name | Sentences | Domain |
|---|---|---|
| `Books` | 1,404 | literature |
| `TED2013` | 155,995 | talks |
| `KDE4` | 229,418 | software docs |
| `TED2020` | 328,791 | talks |
| `wikimedia21` | 506,289 | wikimedia |
| `wikimedia23` | 821,837 | wikimedia |
| `EMEA` (default) | 1,082,144 | medical/legal EU texts |

All URLs point at the OPUS mirror (object.pouta.csc.fi), Moses format, `en-pt` direction.
Downloads are cached under `data/` (gitignored). The LID model is verified by file size and
SHA-256. Corpus zips must contain both nonempty language files, and all member CRCs are
verified. Verified downloads are moved atomically into the cache. Invalid archive entries
trigger a fresh download.

A per-corpus lock protects download, extraction and reading of both language files. Raw
cache reuse requires a matching archive SHA-256 and matching sizes and CRCs for both
extracted language files, which are verified while the sides are read. Complete extractions
are staged in unique temporary directories and published under the lock.

## Cleaning rules (cheap checks first)

1. **Basic** — non-empty, word count within `[--min_len, --max_len]`
2. **ASCII heuristic** — English side must be ASCII, checked before LID
3. **fastText LID** — buffer up to `--batch_size 4096` pairs and predict each line with
   `lid.176`. Both sides must match en/pt with finite confidence ≥ `--lang_score_thresh 0.8`
4. **Noise** — HTTP(S)/www URLs (ignore case), HTML tags, punctuation ratio >
   `--max_punct_ratio 0.3`
5. **Alignment** — en/pt word-count ratio within `[--min_ratio, --max_ratio]`
6. **Dedup** — xxhash64 of length-prefixed UTF-8 text, with exact pair equality checks

The `lid` argument to `clean.clean_parallel_corpus()` accepts a predictor returning one
language and score per input text. All floating-point filter thresholds must be finite.
Cleaning tests use a fake predictor.

## Usage

```bash
pip install -r requirements.txt
python prepare.py --dataset EMEA --vocab_size 32000
# first run also downloads lid.176.bin (~126 MB) into data/models/
```

Output: `data/<corpus>/vocab/{train,valid,test}.{en,pt}` (95/2.5/2.5 split, deterministic
via `--seed`), `train.merged`, and `spm_en_pt.model/.vocab` (BPE, shared pt+en vocab,
pad/unk/bos/eos = 0/1/2/3).

Train and validation counts are rounded down, and test gets the remaining pairs. A nonempty
training split requires at least two cleaned pairs. The validation split is empty when fewer
than 40 pairs survive cleaning.

## Notes

- **`.pt` files** contain Portuguese text (OPUS convention).
- **fastText**: `requirements.txt` requires `fasttext-predict>=0.9.2`, with prebuilt wheels
  for Python versions including 3.13 and the `load_model()`/`predict()` APIs for LID.
  `conda install -c conda-forge fasttext` also provides these APIs.
- **SentencePiece**: BPE training uses its C++ CPU trainer. Wheels are available for Windows
  and Linux.
- Downloads and ZIP extraction use `urllib` and `zipfile` from the Python standard library
  on Windows, Linux and macOS.
