# Verification of the GitHub preparation

All three documented entry points were executed against the preserved local material package: result replay, processed-network/N=50 sampling verification, and CPU model inspection. The prepared-workspace helper was also tested without starting training.

- Frozen ranking and reported evaluation endpoints reproduced.
- All 698 subgraphs of 50 nodes and their adjacency matrices matched exactly.
- All 20 A/B/prior/D checkpoints loaded successfully.
- 198 files in the isolated training-workspace preparation verified.
- 112 Python files compiled; local Markdown links resolved.
- All files are below the GitHub browser per-file size limit; no model weights or raw data archives are included.
- The original full material package remains checksum-identical.
- No training, upload or remote repository creation occurred.

The checks used the existing Python 3.11 environment; fresh-machine installation and full end-to-end retraining were not performed. Machine-readable results are in validation.json.
