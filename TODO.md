# Backlog

- [x] Review the codebase for redundancies, code smells, and unnecessary bloat; simplify it while keeping the code readable and maintainable.
- [ ] Track scaling potential with a metrics table for small, medium, and large configurations.
- [ ] Explore replacing the scalar value head with a WDL value head inspired by Leela.
- [ ] Investigate adding a Smolgen-style module to the model.

## Retrain on the corrected data

- [x] Rebuild the 2M dataset with the notebook's settings. This replaces `data/full_2m`.
- [x] Retrain into a new `--out` folder; old checkpoints are tied to the old data and refuse to resume.
- [x] Compare old and new models with the same `play.py` command, not by validation loss: the validation answers changed too. Done for the 3,000-step and 15,000-step runs, both on the corrected data.
- [ ] Delete `runs/baseline_10k_d128_l4` and `runs/smoke` if no longer needed; they were probably trained on White-relative scores.
