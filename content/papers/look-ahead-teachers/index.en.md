---
title: "Look-ahead Teachers under Period Shift"
date: 2026-12-09
description: "A solo, agent-assisted solution to the Wunder Fund Alpha Connectome Challenge."
summary: "A solo, agent-assisted solution to the Wunder Fund Alpha Connectome Challenge."
ShowReadingTime: false
ShowWordCount: false
ShowShareButtons: false
ShowPostNavLinks: false
ShowBreadCrumbs: false
citation:
  title: "Look-ahead Teachers under Period Shift: A Solo, Agent-Assisted Solution to the Wunder Fund Alpha Connectome Challenge"
  authors: ["Jun, Sunghyun"]
  date: "2026/12/09"
  pdf: "papers/look-ahead-teachers-v1.0.pdf"
  doi: "10.5281/zenodo.25014839"
  number: "Version 1.0"
  keywords: ["knowledge distillation", "time series", "CPU inference", "AVX-512", "Wunder Fund"]
---

A Solo, Agent-Assisted Solution to the Wunder Fund Alpha Connectome Challenge

**Sunghyun Jun** · [ORCID 0009-0001-2391-2315](https://orcid.org/0009-0001-2391-2315)

Technical report, version 1.0, December 2026 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

[PDF](/papers/look-ahead-teachers-v1.0.pdf) · [doi:10.5281/zenodo.25014839](https://doi.org/10.5281/zenodo.25014839) · [Code](https://github.com/sunghyunjun/alpha-connectome-solution)

### Abstract

The Wunder Fund Alpha Connectome challenge asked for streaming predictions of two price-movement targets from limit order book data, scored by a weighted Pearson correlation and run on one CPU core within 60 minutes for 39.4 million rows. This solo entry finished 49th of 1,448 ranked teams (final score 0.67783; first place 0.69039). The solution distills a pool of look-ahead teachers, recurrent models that see the next ten rows of input during training only, into two residual GRU students served by a hand-written bf16 AVX-512 C kernel. Three findings may be useful beyond this competition. First, training and validation data came from different periods: a classifier told them apart with AUC 0.995. Gains measured by cross-validation inside the training data were about twice the gains measured on the later validation data, so a change was adopted only if models trained on the training period also improved the validation period. Second, two final candidates were built from teacher labels trained with different optimizers (AdamW or Muon). They were tied on the public leaderboard (difference -0.00006), but the Muon-teacher submission scored about 0.0034 higher in the final ranking. Third, the work was run as a loop between one person and coding agents. Language models proposed about 460 ideas over 28 rounds and ten were shipped; the look-ahead teacher took shape over two of those rounds, while the Muon optimizer and the final pick came from the author.

### Cite

```bibtex
@techreport{jun2026lookahead,
  author = {Jun, Sunghyun},
  title = {Look-ahead Teachers under Period Shift: A Solo, Agent-Assisted Solution to the {Wunder Fund Alpha Connectome Challenge}},
  institution = {Independent Researcher},
  type = {Technical Report},
  number = {Version 1.0},
  year = {2026},
  month = dec,
  doi = {10.5281/zenodo.25014839}
}
```

### Related writing

[Competition solution](/en/posts/2026-12-10-alpha-connectome-lookahead-teachers/) · [CPU inference kernel](/en/posts/2026-12-10-alpha-connectome-cpu-kernel/)

Reproducing the results requires access to the competition data, which I cannot redistribute.
