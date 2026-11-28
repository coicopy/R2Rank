# Running R2Rank from the GitHub repository

## Offline manuscript-result replay

Run commands from the repository root. Install `requirements.txt`, extract the full archive, and use:

```bash
python run.py reproduce --assets "PATH/TO/R2Rank_Repository_Package_20261128" --out outputs/replay_01
```

The replay verifies the full archive manifest and reconstructs all 3,164 ranked RNAs from the stored prior and averaged corrections. It compares ten methods at K=1–500, recomputes Table S3 statistics, exclusive intersections and global zero-forcing trajectories, and checks the saved external serum and enrichment results. All outputs go to a new directory. It performs no training or downloads.

## Network and subgraph verification

```bash
python run.py network --assets "PATH/TO/R2Rank_Repository_Package_20261128" --out outputs/network_01
```

This reconstructs the processed graph from the six archived relation tables and verifies all 698 fixed 50-node subgraphs. It does not rerun differential-expression preprocessing.

## Model inspection

```bash
python -m pip install -r requirements-model.txt
python run.py inspect-models --assets "PATH/TO/R2Rank_Repository_Package_20261128" --out outputs/models_01
```

This loads 20 A/B/prior/D checkpoints on CPU, checks finite tensors and parameter counts, and performs no optimization. The reference parameter counts are 62,514, 63,667, 15,873 and 4,836, respectively.

## Training source

See `Train/README.md` for creating an isolated working copy. The scientific source is retained with its historical dependency chain. Full end-to-end retraining is not claimed to have been tested during this release preparation. Exact paper ranking reconstruction uses stored temporally averaged score components, rather than only a final checkpoint.

## Common issues

- Pass the extracted archive directory containing `MANIFEST.json`, not its parent or the ZIP file.
- If the output directory exists, choose a new name; no files will be overwritten.
- A checksum mismatch means an archived file changed or the download is incomplete. Restore the matching archive rather than bypassing the check.
- The basic replay needs no GPU or PyTorch. CUDA assumptions apply to historical training scripts only.

The repository launcher works independently of the current directory; relative `--assets` and `--out` paths are interpreted relative to the terminal's current directory.
