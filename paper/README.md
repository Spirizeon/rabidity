# rabidity technical paper

`main.tex` is a self-contained LaTeX article describing the `rabidity` pipeline (the
user-facing name for the `hmcli` source package): headless Heretic ablation, public-corpus
conversion, static-feature conditioning, LoRA fine-tuning, evaluation, benchmarks, and a
novelty analysis.

## Build

```sh
cd paper
pdflatex main.tex
pdflatex main.tex   # second pass for references and hyperlinks
```

Requirements: a TeX distribution with `tikz` (`arrows.meta`, `positioning`, `calc` libraries),
plus `amsmath`, `amssymb`, `geometry`, `array`, `url` and `hyperref`. An inline
`thebibliography` is used, so no BibTeX pass is required. No TeX compiler was available in the
environment where the paper was written; the source was checked for balanced braces and math
delimiters and for escaped special characters, but the PDF was not built here.

## Contents

1. Introduction
2. Background (refusal suppression, LoRA, public corpora)
3. System design -- four TikZ diagrams:
   - end-to-end pipeline
   - headless Heretic control flow
   - static-feature conditioning via inverted index
   - completion-only tokenization and label masking
4. Implementation (dependency strategy, compatibility adaptations, hardware)
5. Experimental results (corpus statistics, ablation run, fine-tuning run, test suite)
6. Benchmarks (runtime table, CPU throughput, reference-ceiling study of proxy gates)
7. Novelty and relation to prior work (comparison table and four specific contributions)
8. Limitations and responsible use
9. Conclusion

## Benchmark data

Timings were measured on the project host with CPU-only PyTorch: corpus build 4.953 s for
14,985 records; preparation 0.529 s with a 10% group-aware holdout; proxy scoring 0.038 s for
1,124 completions; 25 tests in 0.571 s wall time; tiny-model Heretic ablation about 4 s;
CPU LoRA SFT at 512 tokens about 18.4 s/step. The reference-ceiling study scores held-out
ground-truth payloads (243 and 1,124 samples) with the proxy gates, yielding pass rates of
0.3909 and 0.6192 respectively.
