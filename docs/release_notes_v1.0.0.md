First public release of **shiftwatch**: distribution-shift detection for monitoring medical AI after deployment.

- Three shift tests: MUKS (Bonferroni-combined KS), Gaussian-kernel MMD with an exact permutation p-value, classifier two-sample test with a binomial p-value.
- Simulators for subgroup (prevalence) shifts, image degradations and answer noise; detection-rate / false-alarm curves with Wilson intervals; batch monitor; subgroup performance tables; CLI (`test`, `power`, `demo`).
- Demonstrations on public data: NHANES 2009-2014 oral-health questionnaire model and RetinaMNIST (results in `results/`, figures in `docs/figures/`).
- 50 unit tests, CI on Python 3.10-3.12. Technical note attached (technical_note.pdf).

Independent implementation following the study design of Koch, Baumgartner & Berens, npj Digital Medicine 2024 (doi:10.1038/s41746-024-01085-w). Research and education use only; not a medical device.
