---
title: "A CPU Inference Kernel Built with a Coding Agent: Running RNNs on One Core within 60 Minutes"
date: 2026-12-10T00:01:00+09:00
categories: [Engineering]
tags: [Inference, CPU, AVX-512, bf16, Coding Agent, Competition]
description: "Every inference kernel used in my Alpha Connectome solution was written by a coding agent. This post walks through what the agent did, from diagnosing a slow kernel to an AVX-512 C kernel, a paired bf16 weight layout, and the submission's self-check."
summary: "Every inference kernel used in my Alpha Connectome solution was written by a coding agent. This post walks through what the agent did, from diagnosing a slow kernel to an AVX-512 C kernel, a paired bf16 weight layout, and the submission's self-check."
images: ["og/2026-12-10-alpha-connectome-cpu-kernel-en.png"]
draft: false
---

> Part 2 of 2. Part 1, [Look-ahead Teachers and a Shifted Validation Period]({{< relref "posts/2026-12-10-alpha-connectome-lookahead-teachers" >}}), summarizes the whole solution.

Every inference kernel in this post was written by a coding agent (Claude Code). That covers the numba kernel, the C kernel written with AVX-512 intrinsics, the change of weight layout, and the self-check in the submission code. I set the goals and the adoption rules, looked at the results and chose where to go next. The part of kernel work I could hand to the agent was wider than I expected.

The scoring server of the Wunder Fund Alpha Connectome challenge was a single vCPU (AMD EPYC 9224). The model had to carry its state from earlier rows and answer one row at a time, and the 39.4 million rows of the public test had to finish within 60 minutes. That works out to about 91 µs per row on average. How much model fit in that time had a direct effect on the ranking.

This post is an example of kernel development with a coding agent, and goes through what the agent did in order. Run times on the scoring server are in section 4 of the technical report, and detailed measurements are in the experiment log. The kernel code is in `src/nbstep.py` and `src/cstep.c` in the repository.

### 1. What did the agent do, and what did I decide?

The agent wrote the code and took the measurements; I set the rules and made the decisions. The agent wrote the kernels and measured time per row on a Mac, on cloud x86 VMs, and on a Zen 4 instance of the same generation as the scoring server. It also profiled for bottlenecks and wrote the causes into the experiment log.

My rules were two. A kernel change must leave the score unchanged, and it must cut the run time measured on the scoring server. Only changes that passed both went into a submission.

I also decided where to spend more time. The agent wrote a numba kernel for a Transformer model as well, but on x86 it was 6.8 times slower than the GRU kernel and went past 60 minutes. Its report said a C port would take about a day for a small expected gain, so I put that work on hold.

### 2. Why was the first numba kernel slow?

Because the compiler could not vectorize its loops. The agent's first numba kernel computed a dot product for each output, and on x86 it was about 2.3 times slower than ONNX Runtime.

The agent traced this to three causes. The reduction loop of each dot product was not vectorized, and Python-style division-by-zero checks also blocked vectorization. Calls into the math library for functions such as exp and tanh happened about 1,850 times per row.

The redesigned kernel fixed each cause. The weights were stored transposed, and the loop was reordered to multiply one input element by a weight row and add it into every output. The inner loop then reads contiguous memory and adds, which LLVM can vectorize with AVX-512 FMA. The division checks were turned off, and the nonlinear functions were replaced with polynomial approximations.

The new kernel's output differed from ONNX Runtime by at most 1.3e-6. On the Zen 4 instance it took about 24 µs per model, faster than ONNX Runtime at about 42 µs.

The agent also found that the remaining bottleneck was memory. One model's fp32 weights came to about 1.3 MB, larger than the 1 MB L2 cache of one core, so every row read the weights again from L3. The weights were therefore stored in bf16, with multiplication and accumulation in fp32. The agent first confirmed that bf16 weights left the validation score unchanged.

### 3. What changed with the C kernel?

Run time dropped to 0.83 times with the same models and the same score. On the scoring server it went from 49 min 37 s to 41 min 22 s (Figure 1).

The agent wrote the matrix-vector products directly with AVX-512 intrinsics and had the submission code compile them with gcc at start-up. bf16 weights are turned back into fp32 by shifting left 16 bits. bf16 is the top 16 bits of fp32, so moving the bits is enough and no bf16-specific instruction is needed.

The score stayed the same because the agent matched the order of additions to the numba kernel. Floating-point addition gives slightly different results when the order changes. Both kernels add each output's terms into a single accumulator in input order.

{{< svg name="fig1-runtime.en.svg" caption="Figure 1. Submission run times measured on the scoring server. Blue bars are before a change, orange-outlined bars after, and the dashed line is the 60-minute limit." >}}

### 4. Where did the paired weight layout come from?

It was one of four changes the agent tried after reading a profile. The profile showed the kernel running at about a tenth of the theoretical FMA throughput. The four changes, tried in turn, were splitting the accumulator into several, raising the compiler optimization level, a paired bf16 layout, and int8 weights.

The results were mixed. Split accumulators were slower at the default optimization level. With int8, conversion cost cancelled the savings in bytes read and gave no consistent gain, so it was dropped. The combination adopted was the paired layout with `-O3`, and its output matched bit for bit.

The paired layout changes only how the weights are stored. The first C kernel read 256 bits and turned 16 bf16 values into one fp32 vector. In the new layout, within each 32-column block, 32-bit slot k holds the bf16 values of column k and column 16+k (Figure 2). One 512-bit load then gives columns 0-15 by a left shift and columns 16-31 by an AND that keeps the high 16 bits.

{{< svg name="fig2-paired-bf16.en.svg" caption="Figure 2. The paired layout. One 512-bit load yields two fp32 vectors through a shift and an AND." >}}

On the scoring server, the same two-model set went from 52 min 26 s to 37 min 56 s with no change in score, or 0.72 times. That room let the 6-layer, width-128 model go into the submission, and the final two-model submission finished in 48 min 51 s.

### 5. How were the agent's mistakes caught?

One showed up as an error on the scoring server, and checks were added afterwards. A submission with two models of different sizes ended in an error. The C wrapper the agent wrote used the first model's layer count and width for every model, so all of the second model's predictions became NaN.

The submission code already had a guard against this. At start-up it compares the C kernel and the numba kernel on 300 random input rows, uses the C kernel only if the maximum difference is within 1e-4, and otherwise falls back to numba. But the comparison did not treat NaN as a mismatch, so the fallback never triggered.

The agent reproduced the error on an x86 VM and fixed two things. Each model now uses its own layer count and width, and a NaN counts as a mismatch. Part of the cause was that the Mac is ARM, where the C kernel does not run, so only the numba path had been checked. After that, any change to a kernel or a model configuration was checked on an x86 VM before submission.

### Closing

The agent took on the kernel code, the measurements and the diagnoses; I set the rules and chose the next direction. With the resulting kernel, the same two models went from 52 min 26 s to 37 min 56 s, and that room went into a larger model.

There are limits. One of the agent's bugs surfaced only after a submission ended in an error. I did not measure how much of the saved time came from memory reads versus conversion instructions. I did not compare against a kernel using the bf16 dot-product instructions the EPYC 9224 supports, and the only server measured was the competition's scoring server. If anyone has written kernels for the same conditions in a different way, I would like to compare.

- Technical report: [doi.org/10.5281/zenodo.25014839](https://doi.org/10.5281/zenodo.25014839) · [Abstract and PDF](/en/papers/look-ahead-teachers/)
- Code: [github.com/sunghyunjun/alpha-connectome-solution](https://github.com/sunghyunjun/alpha-connectome-solution)
