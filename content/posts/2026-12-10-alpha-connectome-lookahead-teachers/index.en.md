---
title: "Look-ahead Teachers and a Shifted Validation Period: An Alpha Connectome Solution"
date: 2026-12-10T00:00:00+09:00
categories: [Engineering]
tags: [Machine Learning, Time Series, Knowledge Distillation, Competition]
description: "A summary of my solo solution to the Wunder Fund Alpha Connectome challenge, which placed 49th of 1,448 teams. Labels came from a teacher that sees the next 10 rows during training, changes were adopted only if they held on a later period, and the final picks covered two label lineages the public score could not separate."
summary: "A summary of my solo solution to the Wunder Fund Alpha Connectome challenge, which placed 49th of 1,448 teams. Labels came from a teacher that sees the next 10 rows during training, changes were adopted only if they held on a later period, and the final picks covered two label lineages the public score could not separate."
images: ["og/2026-12-10-alpha-connectome-lookahead-teachers-en.png"]
draft: false
---

> Part 1 of 2. Part 2, [A CPU Inference Kernel Built with a Coding Agent]({{< relref "posts/2026-12-10-alpha-connectome-cpu-kernel" >}}), covers the kernel that ran this solution on one CPU core within 60 minutes.

Solutions shared after forecasting competitions often follow the same pattern. Several models are trained and ensembled, and a change is kept when the cross-validation score goes up. This rests on one assumption: a gain measured on the data you have will hold on the data that is scored later.

In the Alpha Connectome challenge run by Wunder Fund, that assumption did not hold well. The training and validation data came from different periods. Scoring also had to finish within 60 minutes on one CPU core, so a large ensemble was not an option. This post records what actually raised the score under those conditions.

The task is to predict two price-change targets from order book snapshots of two instruments, one row at a time. Each sequence is 20,000 consecutive snapshots, and the model must carry its state from earlier rows and answer row by row.

The metric is a Pearson correlation weighted by |y|, and the public test alone has 39.4 million rows to process within 60 minutes. Working alone, I placed 49th of 1,448 teams (final score 0.67783; first place 0.69039). This post keeps to questions and answers. The evidence and detailed settings are in the technical report and the repository.

### 1. Why couldn't the cross-validation score be trusted as is?

Because the training and validation data came from different periods. A classifier trained to tell their rows apart reaches an AUC of 0.995, which means the two sets are almost perfectly separable.

In that situation, cross-validation inside the training data looks better than it should. In early experiments, gains measured by cross-validation were about twice the gains measured on the later validation data. Changes that only worked within one period were being rewarded.

So I fixed the adoption rule before running experiments. Five fold models trained on the training data alone predict the validation data, which is split into halves A and B. Compared seed against seed, the gain must be at least +0.0005 for one seed or at least +0.0003 averaged over two seeds. Neither A nor B may get worse, and the cross-validation gain must not be negative (Figure 1).

{{< svg name="fig1-cv-vs-period.en.svg" caption="Figure 1. Cross-validation scores folds within the training data. The cross-period check scores the later validation data with fold models trained on the training data, and requires no loss on either half A or half B." >}}

Later I added one exception. Looking back over public leaderboard results, cross-validation gains matched the public score better than cross-period gains did (correlation +0.70 versus +0.17). Only 13 to 16 pairs of changes were compared, though, so the difference between the two correlations is not statistically solid.

Under the exception, a change with a cross-validation gain of at least +0.0010 stayed on the list for a public test even if it failed the rule. The final submission discussed in section 4 survived because of this exception.

### 2. What broke through the plateau?

Using as labels the outputs of a teacher that sees the next 10 rows during training (a look-ahead teacher). Before that, distilling several causal models into one student had raised the public score from 0.6524 to 0.6589, and it stopped there.

The teacher is the same recurrent network as the student. At row t, however, it also receives the input at row t+10 and the mean of rows t+1 through t+10 (Figure 2). Because it sees the future, it cannot run at test time and is used only to make training labels. This is a form of learning with privileged information, where some information is available only during training.

{{< svg name="fig2-lookahead-teacher.en.svg" caption="Figure 2. The student sees rows up to t, as in real inference. The teacher also receives information from the next 10 rows and makes the label for row t. Dashed orange marks inputs used only in training." >}}

Training on labels that saw the future does not bias the student, and expectations explain why. If the teacher's output is close to the expectation conditioned on the future, averaging it again over what the student can see gives the same expectation the student was meant to predict. From the student's side, the target is unchanged and the label is less noisy.

The argument holds only on rows the teacher did not train on, because on its own training rows the teacher memorizes the noise too. Switching to out-of-fold teacher predictions raised one fold's score by about +0.0010 more.

With the first teacher, the single-model public score rose from 0.6589 to 0.6619, and a three-model ensemble reached 0.6628. Ten rows was the best horizon. Gains over the base student were +0.0035 at 5 rows, +0.0051 at 10 rows and +0.0047 at 20 rows.

### 3. How was the final label made?

In four steps. First, five look-ahead teachers were trained on folds of the training and validation data, and each teacher's output on the fold it had not seen became the first label. Ten students of different sizes were trained on that label. The final label is an even mix of the ten students' mean and the first label. Last, the two students that were actually submitted were trained on this label.

Every model in this chain used the Muon optimizer for matrix parameters and AdamW for the rest. Switching only the optimizer to Muon raised the cross-period score by +0.0010 and the public score by +0.0012.

### 4. How were the final submissions chosen?

By picking both label lineages that the public score could not tell apart. The final ranking was decided by rescoring on held-out private data, and each participant could pick up to three submissions.

The two candidates had almost the same public score. The submission built from AdamW-teacher labels (AdamW-1 below) scored 0.66735, and the one with every teacher rebuilt with Muon (Muon below) scored 0.66729. The difference of −0.00006 is smaller than the spread from changing only the seed (about 0.00035).

The Muon lineage looked good in cross-validation (+0.0027 to +0.0032), but in the cross-period check one half moved −0.0005 and the other +0.0004, so it failed the rule. It stayed a candidate because of the exception in section 1. I picked these two plus an AdamW-lineage submission that shares no model with AdamW-1 (AdamW-2 below).

{{< svg name="fig3-public-vs-final.en.svg" caption="Figure 3. Public and final scores of the three picks. Solid blue is the AdamW-teacher lineage; dashed orange is the Muon-teacher lineage." >}}

In the final ranking Muon scored 0.67783, and AdamW-1 and AdamW-2 both scored about 0.6744 (Figure 3). The gap of +0.0034 is about nine times the seed-to-seed standard deviation. Without the Muon pick, the rank would have been about 97th.

This does not show that the Muon lineage is better in general. The choice was made once. What it confirmed is only that the public score could not rank the two lineages.

### 5. How was the work split with the coding agent?

I owned the hypotheses, the adoption rules and every decision. A coding agent (Claude Code) did the implementation and the runs. It wrote the data loading, the training loop, model export and the inference kernels, and launched the experiments. The one-line record it kept for each experiment grew to 410 rows over eight weeks.

When the score stalled, the same written brief went to several language models for ideas. Over 28 rounds they proposed about 460 ideas; about 30% were tested and 10 were shipped (Figure 4).

{{< svg name="fig4-idea-funnel.en.svg" caption="Figure 4. Share of the language models' ideas that were tested and shipped. Bar length is proportional to the number of proposals." >}}

The look-ahead teacher in section 2 came out of this process. In round 18, two Claude models ranked a teacher that uses training-only information near the top, and that became the first teacher. In round 19, two Gemini models ranked a teacher that takes future rows as input first, and that became the form of the final teacher. The Muon optimizer, on the other hand, was on no model's list; I found it and added it myself, and I made the final pick in section 4.

Results from the agent were checked before use. A floating-point hash that mapped identical order book states to different values invalidated two experiments. An evaluation harness that credited pure-noise features with +0.0028 was caught by running a noise-only control alongside.

Training ran on a single L4 GPU on Colab Pro. Compute and model API use together cost roughly 250 US dollars.

### 6. Did other teams use similar methods?

The look-ahead teacher was not unique to this solution. The 57th-place team distilled eight GRU models from a bidirectional teacher with a 100-row window and reported it as their largest gain (+0.003). The 58th-place team used a teacher that sees the next 20 or 50 rows and found 100 to 500 rows harmful.

Here, 10 rows beat 5 and 20 rows, a shorter horizon than either team's. The winning team did not publish their solution, so what set the top teams apart is unknown.

### Closing

With training and scoring on different periods, two things raised the score. One was adopting only changes that held across periods. The other was making less noisy labels with a look-ahead teacher. The final rank was set by picking both lineages the public score could not separate.

There are limits. The final choice was made once, so it is weak evidence that either label lineage is better in general. The competition data cannot be redistributed, so only people who have the data can reproduce the results. If more results with different look-ahead horizons from this competition are published, I would like to compare them.

- Technical report: [doi.org/10.5281/zenodo.25014839](https://doi.org/10.5281/zenodo.25014839) · [Abstract and PDF](/en/papers/look-ahead-teachers/)
- Code: [github.com/sunghyunjun/alpha-connectome-solution](https://github.com/sunghyunjun/alpha-connectome-solution)
