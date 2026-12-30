# Backlog

- [x] Review the codebase for redundancies, code smells, and unnecessary bloat; simplify it while keeping the code readable and maintainable.
- [ ] Track scaling potential with a metrics table for small, medium, and large configurations.
- [ ] Explore replacing the scalar value head with a WDL value head inspired by Leela.
- [ ] Investigate adding a Smolgen-style module to the model.

## Retrain on the corrected data

- [ ] Rebuild the 2M dataset with the notebook's settings. This replaces `data/full_2m`.
- [ ] Retrain into a new `--out` folder; old checkpoints are tied to the old data and refuse to resume.
- [ ] Compare old and new models with the same `play.py` command, not by validation loss: the validation answers changed too.
- [ ] Delete `runs/baseline_10k_d128_l4` and `runs/smoke` if no longer needed; they were probably trained on White-relative scores.
