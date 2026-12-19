# Who Plays When?

Open the notebooks from this folder, in order. Saved outputs use the original archived evidence; full training and audio inference are optional. Python dependencies: `pip install -r requirements.txt`.

- `01_Data.ipynb` — work-level splits and frame activity.
- `02_CNN.ipynb` — base CNN, frozen classifier refinement, dropout and error analysis.
- `03_Context_URMP.ipynb` — pooled-feature correction and matched URMP overlap experiment.

## Optional recomputation

Keep the extracted repository as the notebook working directory. Enable individual switches only when needed. For full training, prepare MusicNet log-mel features with `data.prepare()` (uses the pinned public MusicNet audio mirror; existing `mn/*.npy` are reused). Raw files can be placed under `raw/`; set MUSICNET_DATA and MUSICNET_AUDIO to a different local root if needed. The refinement uses the original time-stratified and isolated excerpts; `data.prepare_refinement()` restores missing files. The original standard refit checkpoint was not found, but its measured counts are included.

The original experiment input archive contains `real.zip` and all five `context.zip.part00`–`part04` files. Download into `inputs/` for the corresponding optional training cells. Their original SHA-256 hashes are checked before extraction. The original feature archive also stores existing MusicNet full features (the training script expects individual `mn/mn<ID>.npy` arrays). No audio or multi-GB caches are committed.

`models/` holds the recovered base, solo-refit, residual, dropout, overlap and context checkpoints. `results/` contains five consolidated files: study metadata, training curves, per-recording confusion counts, exposure checks, and URMP predictions. The paper experiments and all fitted checkpoints are retained. The context adjustment was selected after looking at holdout errors; the earlier validation-selected four-class context model is retained for comparison.

## Verification

Notebooks' default cells were executed locally against recovered counts and labels. This reproduces the paper's split counts, primary macro/viola F1, exact lineups, per-instrument precision/recall, dropout results and URMP rates. No expensive GPU training was rerun. Optional training/inference code was syntax-checked but not runtime-tested in this environment (PyTorch and audio dependencies were unavailable). The saved residual comparison recovered from the wider CNN study reports **76.65% validation / 82.39% holdout**; the supplied paper reports **75.07% / 82.04%**. It is not the same verified result; the notebook shows the archive values rather than substituting paper numbers.

Source evidence: archived CNN measurements and executed notebooks, prior architecture study, and joint training sources. The private source archives are not included in this public repository.
