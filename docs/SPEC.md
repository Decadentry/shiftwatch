# shiftwatch - specification (internal planning note)

Source paper: Koch LM, Baumgartner CF, Berens P. Distribution shift detection for the postmarket
surveillance of medical AI algorithms: a retrospective simulation study. npj Digit Med 2024;7:120.
doi:10.1038/s41746-024-01085-w (CC BY 4.0). Authors' code: github.com/lmkoch/postmarket-shift-detection
(MIT; EyePACS-specific research code). shiftwatch is an independent implementation (no code copied).

Problem: after deployment, a medical AI model may see a population or acquisition mix that differs
from its validation data. Two-sample tests on model inputs/embeddings/outputs can flag such shifts.

Paper (our words): DR grading model on 130,486 EyePACS retinal images; simulated subgroup shifts
(sex, ethnicity, co-morbidity, image quality); compared classifier-based test (C2ST), deep-kernel MMD
and MUKS on detection rate vs sample size. C2ST best overall; sex shifts needed > 30,000 images.

What we add (edges): pip-installable, typed, tested library (MUKS, MMD permutation, C2ST with exact
binomial p); subgroup and acquisition shift simulators; power/false-alarm curves with Wilson CIs;
batch monitor; subgroup performance table; CLI (test, power, demo); two open demonstrations on public
data: (1) dental - NHANES 2009-2014 oral-health questionnaire model, shifts in sex, ethnicity,
diabetes, age and questionnaire-answer noise, where the shifted attribute is NOT a detector feature;
(2) imaging - RetinaMNIST (CC BY 4.0) acquisition shifts (blur, noise, brightness, contrast,
down-sampling) and a referable-DR prevalence shift, detectors on an MLP's embeddings/outputs.
Differences: no deep kernel, no image-level C2ST CNN, tiny public data; results are not comparable in
absolute size to the paper and are not a re-analysis.

Metrics: detection rate at alpha 0.05 over 100 replicates, Wilson 95% CI; empirical false-alarm rate
under no shift; minimum n reaching 80% detection.
Acceptance: tests pass on 3.10-3.12; false-alarm rates within binomial range of 0.05; all README/tech-
note numbers from results/*.json.
Repo: Decadentry/shiftwatch - "Distribution-shift detection for monitoring medical AI after
deployment (MUKS, MMD, classifier tests), with dental NHANES and RetinaMNIST demonstrations."
Topics: distribution-shift, dataset-shift, post-market-surveillance, ai-monitoring, medical-ai,
dental-ai, oral-health, two-sample-test, nhanes, medmnist.
