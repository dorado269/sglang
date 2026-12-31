# MI455X AgentX upstream tracker

**Qwen3.8-Flash-Next · MI455X (gfx1250) · TP1**

Move the AgentX optimizations from Xiaobo’s AITER and SGLang forks into upstream main. Verify correctness and measure the integrated stack against a matched reference before reporting performance.

**Snapshot** 2026-12-31 06:59 UTC · Waiting for an isolated GPU allocation

## Current progress

| Workstream | Upstream drafts | Merged | Author reviews | Hardware |
|---|---:|---:|---|---|
| ROCm/aiter | 6 | 0 | Two passes on all 6 | Pending |
| sgl-project/sglang | 26 | 0 | Two passes on all 26 | Pending |

Next, verify the grouped GEMM cache key and the Mamba copy fence in isolation. The first proposed window is **one MI455X for four hours**. Both checks can run with small fixtures. No window is booked.

- [x] Map 54 work items to 32 upstream PRs. Exclude the already merged parking change in [#51060](https://github.com/sgl-project/sglang/pull/51060), temporary counters and withdrawn experiments.
- [x] Include [Xiaobo’s SGLang PR #83](https://github.com/xiaobochen-amd/sglang/pull/83) in [#63466](https://github.com/sgl-project/sglang/pull/63466). Direct prompt matching and opt-in ranking reuse are separate comparisons. Reuse defaults off, with 32 requests refreshed at the head and an eight-pass refresh period.
- [x] Complete two author review passes and targeted host-only checks for each PR. Seven heads received follow-up fixes. All reviewed heads match the current remote revisions.
- [x] Assemble and apply the two combined changes in isolated Git indexes. The resulting trees cover 38 AITER and 94 SGLang paths. GitHub reports all 32 drafts as mergeable. Several consumers still need provider PRs before they can run.
- [ ] Complete independent upstream review, hardware correctness, quality and performance validation. No upstream head has a new MI455X performance result yet.

## TODO in execution order

1. [ ] **Correctness first.** Reproduce the width collision for [#10506](https://github.com/ROCm/aiter/pull/10506) and the delayed producer for [#63464](https://github.com/sgl-project/sglang/pull/63464). Compare each parent and candidate in isolation before serving.
2. [ ] **Bring up the stack.** Verify page and compression alignment, FP8 layouts, actual selected kernels and the older AITER fallback. Exercise graph replay and mixed accept/reject paths.
3. [ ] **Measure the individual changes.** Compare MoE, GEMM, sparse attention, GDN, PLE, MTP and host transfers separately. Check the new router with both versions of AITER. Confirm the requested path ran before timing it.
4. [ ] **Validate serving.** Run real-acceptance chat, GSM8K, long-context retrieval and forced host eviction/load-back. Test fresh ranking, prompt-only and opt-in reuse on the same queue trace. Hold the combined host budget fixed.
5. [ ] **Measure performance.** Establish A/A variance, then compare fresh servers in A/B/B/A or B/A/A/B order. Record acceptance, throughput, first-token and inter-token latency, errors and trace coverage. Keep the historical simulated-acceptance run separate.
6. [ ] **Prepare each PR for upstream review.** Resolve overlapping work, attach evidence to the exact tested head and request maintainer CI approval as each change becomes ready. Check portability on affected non-target devices.
7. [ ] **Finish integration.** Replace the staging pin in [#63492](https://github.com/sgl-project/sglang/pull/63492) with an accepted AITER revision containing the needed changes. Rebuild both gfx1250 images and verify the recipe in [#63493](https://github.com/sgl-project/sglang/pull/63493). Record image digests and obtain the two documentation previews.

## How to read the checks

All six AITER heads have green lightweight checks. Heavy operator tests are pending. All 26 latest SGLang title checks passed. The SGLang aggregate statuses still show failures. For 23 code drafts the only failing latest job is `pr-test-finish` at [Require that tests ran](https://github.com/sgl-project/sglang/blob/6c72b02e581f7a0fa975baadfb2323b413ec9b89/.github/workflows/pr-test.yml#L726-L732) because tests were skipped. The other three have no failing latest job and retain earlier title failures in their histories. Two need Mintlify preview approval and the image pin is provisional.

## Integration order

- **MoE.** Test [#10506](https://github.com/ROCm/aiter/pull/10506) and [#10510](https://github.com/ROCm/aiter/pull/10510) with [#10511](https://github.com/ROCm/aiter/pull/10511). Compare [#63471](https://github.com/sgl-project/sglang/pull/63471) with and without the prepared layout supplied by [#10511](https://github.com/ROCm/aiter/pull/10511). The wave optimization in [#10508](https://github.com/ROCm/aiter/pull/10508) is optional for [#63476](https://github.com/sgl-project/sglang/pull/63476).
- **GDN.** Start with [#63475](https://github.com/sgl-project/sglang/pull/63475) and [#63482](https://github.com/sgl-project/sglang/pull/63482), then [#63484](https://github.com/sgl-project/sglang/pull/63484). Include [#63469](https://github.com/sgl-project/sglang/pull/63469) before adding [#63480](https://github.com/sgl-project/sglang/pull/63480).
- **QSA.** Combine [#63476](https://github.com/sgl-project/sglang/pull/63476) and [#63486](https://github.com/sgl-project/sglang/pull/63486) before [#63481](https://github.com/sgl-project/sglang/pull/63481). Include [#63469](https://github.com/sgl-project/sglang/pull/63469) and [#63482](https://github.com/sgl-project/sglang/pull/63482) before enabling [#63485](https://github.com/sgl-project/sglang/pull/63485) on that stack.
- **Startup.** Bring in [#63491](https://github.com/sgl-project/sglang/pull/63491) after [#63481](https://github.com/sgl-project/sglang/pull/63481) and [#63484](https://github.com/sgl-project/sglang/pull/63484) supply the warmup entry points.
- **Deployment.** The official AITER parent in [#63492](https://github.com/sgl-project/sglang/pull/63492) predates these six drafts. Use the assembled AITER sources for pre-merge validation. Keep [#63493](https://github.com/sgl-project/sglang/pull/63493) experimental until the accepted image is tested.

## Upstream PRs

### AITER · GEMM, selection and MoE

| PR and reviewed head | Change | State | Next check |
|---|---|---|---|
| [#10506](https://github.com/ROCm/aiter/pull/10506) [`5b570a508a`](https://github.com/ROCm/aiter/commit/5b570a508acb70dad2775d1a53b061f7d7ba4f4c) | Key the grouped A8W4 GEMM handle by N to prevent reuse across expert widths. | Draft · Light checks passed | Alternate N=1280 and 1536 in both orders. Check cache hits, JIT, AOT and graph replay. |
| [#10507](https://github.com/ROCm/aiter/pull/10507) [`0af9395e67`](https://github.com/ROCm/aiter/commit/0af9395e6744411b6896daa387f989ce3199aad2) | Tune the BF16 Gluon router GEMM for N=512 and K=2560 above 256 rows. | Draft · Light checks passed | Trace tile selection at 256/257 and 8192/8193. Check the untuned fallback. |
| [#10508](https://github.com/ROCm/aiter/pull/10508) [`8272ef6e0a`](https://github.com/ROCm/aiter/commit/8272ef6e0aaab073315c95044f381bd682316cb5) | Use one wave per eligible row for stable, index-only top-512 decode. | Draft · Light checks passed | Compare tied indices, packed offsets and short rows against the radix path. |
| [#10509](https://github.com/ROCm/aiter/pull/10509) [`dea63482e8`](https://github.com/ROCm/aiter/commit/dea63482e85d013ab84115ce510f259ed75a1a2b) | Add compute-bound per-token and per-channel FP8 projection tiles and large-M selection. | Draft · Light checks passed | Verify scales, alignment and packed K. Trace which tuned rows actually run. |
| [#10510](https://github.com/ROCm/aiter/pull/10510) [`fbcab3f9fd`](https://github.com/ROCm/aiter/commit/fbcab3f9fdec8708e0bba4efa8bddd44cf91ad52) | Extend the fused MoE scan to 513–1024 experts and specialize large gathers. | Draft · Light checks passed | Compare maps and reductions at 512/513 and 1024/1025 experts, including duplicate and empty routes. |
| [#10511](https://github.com/ROCm/aiter/pull/10511) [`81ff0fcae4`](https://github.com/ROCm/aiter/commit/81ff0fcae4eb0242e4ab33d78754c833956f8887) | Reuse the prepared route layout and specialize grouped MXFP4 decode, quantization and prefill. | Draft · Light checks passed | Check single-use handoff, padding, alternating widths and cluster synchronization. Measure decode and prefill separately. |

### SGLang · Scheduling and host cache

| PR and reviewed head | Change | State | Next check |
|---|---|---|---|
| [#63464](https://github.com/sgl-project/sglang/pull/63464) [`4f2ae74b95`](https://github.com/sgl-project/sglang/commit/4f2ae74b95ba2b47f32e1cd84c12e70ed9608a77) | Fence host-only Mamba backup behind the forward producer when the WAR barrier is off. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52908027782/job/163798617791) | Delay a writer on a separate stream and compare saved and restored bytes with the barrier on and off. |
| [#63466](https://github.com/sgl-project/sglang/pull/63466) [`5ecd3ea20d`](https://github.com/sgl-project/sglang/commit/5ecd3ea20db4badb8f5e2bf92dc11867fc2452ba) | Match an untouched prompt directly and optionally reuse shortest-prefill-first ranking results from fork PR 83. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52908685261/job/163800768149) | Compare fresh matching, prompt-only and reuse. Check eviction, admission, fairness and tail latency. |
| [#63486](https://github.com/sgl-project/sglang/pull/63486) [`81af122cf0`](https://github.com/sgl-project/sglang/commit/81af122cf052c9d30681444ece210ac85b4386fa) | Align QSA truncation and end shortened Mamba continuations on cache pages. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52910659948/job/163807198792) | Exercise nonzero prefixes, sub-page budgets, final chunks and forward progress. Compare restored state. |
| [#63483](https://github.com/sgl-project/sglang/pull/63483) [`601fc1c492`](https://github.com/sgl-project/sglang/commit/601fc1c492fef8b5402e5b36e26d546d014c48f6) | Optionally refresh host Mamba recency on a hit or reuse of an existing state. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52909918123/job/163804751452) | Replay identical prefix traces with the option off and on. Check lock, unlock and eviction order. |
| [#63488](https://github.com/sgl-project/sglang/pull/63488) [`80b0a03a0e`](https://github.com/sgl-project/sglang/commit/80b0a03a0e7a3f7497ce950f656c36a32fbde5bd) | Use opt-in HIP transfers for eligible pinned PLE and N-gram side-state rows. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52910053688/job/163805247145) | Check index staging lifetime, alignment, round trips and pageable fallback. |
| [#63489](https://github.com/sgl-project/sglang/pull/63489) [`90e333cf9a`](https://github.com/sgl-project/sglang/commit/90e333cf9adb9ed9b40c23b8ff4474a45eddb5f4) | Distribute gfx1250 host copies over up to 32 workgroups in 32 KiB units. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52910070080/job/163805283724) | Test aligned tails, permuted indices, bidirectional bandwidth and CUDA fallback. |
| [#63490](https://github.com/sgl-project/sglang/pull/63490) [`6b8a73815a`](https://github.com/sgl-project/sglang/commit/6b8a73815a03efa69a0a4e9969098085fd66187f) | Load recurrent state before interleaved KV layers while retaining readiness callbacks. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52910642698/job/163807175962) | Trace layer events through mixed layouts and pipeline stages without Mamba layers. |
| [#63487](https://github.com/sgl-project/sglang/pull/63487) [`cf2f4d77d0`](https://github.com/sgl-project/sglang/commit/cf2f4d77d0e2ffa2ade71305eff0178d8e21c3ce) | Explain the upstream additive HiCache options for fixed total host budgets. | Draft · [Preview pending](https://github.com/sgl-project/sglang/pull/63487#issuecomment-8245600679) | Verify the actual pool allocations and rounding. Obtain a documentation preview. |

### SGLang · Quantization, routing and model execution

| PR and reviewed head | Change | State | Next check |
|---|---|---|---|
| [#63467](https://github.com/sgl-project/sglang/pull/63467) [`109d214b6c`](https://github.com/sgl-project/sglang/commit/109d214b6c0d584cdc18c1afd5eb03b19e9b4940) | Add 137 FP8 and 102 BF16 GEMM rows for gfx1250 with 256 CUs. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52908736294/job/163800929716) | Check installed and candidate AITER tables, user overrides and dispatch hits for both buckets and exact shapes. |
| [#63469](https://github.com/sgl-project/sglang/pull/63469) [`206ddb0597`](https://github.com/sgl-project/sglang/commit/206ddb059708f5a3283ed68733fa01e9f6137d6e) | Support Quark per-channel FP8 weights with dynamic per-token activations on gfx1250. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52909139462/job/163802234088) | Compare packed and narrow partitions, missing AITER support, multimodal calls and dequantized fallbacks. |
| [#63471](https://github.com/sgl-project/sglang/pull/63471) [`2be10f3e9e`](https://github.com/sgl-project/sglang/commit/2be10f3e9ebf401743c0a007acc65d934115618b) | Fuse Qwen router selection and shared-expert append with an optional prepared layout. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52909287071/job/163802695015) | Check IDs, weights, capture and cleanup after exceptions with and without the new AITER API. |
| [#63472](https://github.com/sgl-project/sglang/pull/63472) [`24cc5d3290`](https://github.com/sgl-project/sglang/commit/24cc5d329008d6d703d3e1a12cd1af6009272906) | Specialize hyperconnection decode mixing and tiled prefill on gfx1250. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52909302446/job/163802735556) | Compare deferred and immediate combine at the row thresholds. Check gfx950 and the optional folded normalization. |
| [#63473](https://github.com/sgl-project/sglang/pull/63473) [`ac6e366b17`](https://github.com/sgl-project/sglang/commit/ac6e366b17d0d44b006b9aae96674d446218b774) | Fuse MTP embedding preparation and input normalization and tune projections. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52909343389/job/163802879479) | Check sharded row masks, normalization, stream counters and repeated graph replay through 384 rows. |
| [#63474](https://github.com/sgl-project/sglang/pull/63474) [`7c0a100697`](https://github.com/sgl-project/sglang/commit/7c0a1006975d0071c537b2fb195166e74a1b5e04) | Split large row argmax and tune logits conversion without advancing draft positions for standalone selection. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52910733393/job/163807440459) | Check index dtype, ties, nonfinite rows and original position updates in draft mode. |

### SGLang · GDN, convolution and speculative state

| PR and reviewed head | Change | State | Next check |
|---|---|---|---|
| [#63475](https://github.com/sgl-project/sglang/pull/63475) [`21c229ab79`](https://github.com/sgl-project/sglang/commit/21c229ab793696232c78f00f0e10dcf674884e07) | Add strided gated delta network chunk kernels and quantized gated normalization. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52909530497/job/163803581357) | Compare chunk tails, tracking snapshots, padding and final state against the generic implementation. |
| [#63482](https://github.com/sgl-project/sglang/pull/63482) [`f22c0bc063`](https://github.com/sgl-project/sglang/commit/f22c0bc06316a36b484a22f1c4476e675d1f87f3) | Fuse accepted recurrent-state scatters and specialize GDN and PLE convolution. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52909901927/job/163804711285) | Compare live and tracked slots after partial acceptance, rejection, retraction and replay. |
| [#63484](https://github.com/sgl-project/sglang/pull/63484) [`a4b10dd0e9`](https://github.com/sgl-project/sglang/commit/a4b10dd0e94c769825a28af2c95b74ca16bd9f6f) | Specialize GDN prefill, captured metadata and ReplaySSM verification and commit. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52909999680/job/163805035633) | Sweep ring wraps, rejection depth and ragged replay. Compare the 16-record BF16 path with generic commit. |
| [#63480](https://github.com/sgl-project/sglang/pull/63480) [`cd3e9f6c18`](https://github.com/sgl-project/sglang/commit/cd3e9f6c18602aa47ab5136be0ee7393b9532573) | Share FP8 input quantization and pass packed GDN projections as views. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52909864452/job/163804600628) | Verify downstream strides, scales and tuple inputs in prefill and speculative verification. |

### SGLang · QSA and attention projections

| PR and reviewed head | Change | State | Next check |
|---|---|---|---|
| [#63476](https://github.com/sgl-project/sglang/pull/63476) [`f6543215b4`](https://github.com/sgl-project/sglang/commit/f6543215b49775a2ba0aa27ab1e7f9ee9660daca) | Score QSA queries with Triton or Gluon and select eligible rows with AITER radix top-k. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52909823821/job/163804458070) | Compare BF16 and E4M3, relative offsets, paged decode and fallback on short or empty rows. |
| [#63477](https://github.com/sgl-project/sglang/pull/63477) [`435ea959a4`](https://github.com/sgl-project/sglang/commit/435ea959a48ae30c31157ed63e55c383a809461e) | Fuse the FP8 KV cast and store for valid rows in supported cache layouts. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52909838418/job/163804497825) | Compare bytes at rounding and overflow boundaries. Confirm the padding slot stays untouched. |
| [#63478](https://github.com/sgl-project/sglang/pull/63478) [`00399766e9`](https://github.com/sgl-project/sglang/commit/00399766e998ed4cb6f1dce02be4b04698208b06) | Tile QK Gemma RMSNorm and gate rows for the supported head geometry. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52909849891/job/163804551100) | Check separate Q and K weights, epsilon and the 9216-query-row crossover. |
| [#63481](https://github.com/sgl-project/sglang/pull/63481) [`e186c96006`](https://github.com/sgl-project/sglang/commit/e186c960064f54c9f316fedc5d0c0e800dbb0357) | Keep block rows through QSA, reuse prefill tables and specialize sparse decode and prefill. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52909879675/job/163804650708) | Check aligned prefixes, partial groups, table lifetime and split-K fallbacks. Measure whether the transpose path is needed. |
| [#63485](https://github.com/sgl-project/sglang/pull/63485) [`b97c30d660`](https://github.com/sgl-project/sglang/commit/b97c30d660bede2a4ca5a990dd56d707a7f4e1f0) | Overlap QSA indexing with projections and supply gated FP8 output to the projection. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52910012377/job/163805067362) | Check stream joins, idle and padded rows, graph breaks and single consumption of the FP8 attachment. |

### SGLang · Startup, images and deployment

| PR and reviewed head | Change | State | Next check |
|---|---|---|---|
| [#63491](https://github.com/sgl-project/sglang/pull/63491) [`f718270b12`](https://github.com/sgl-project/sglang/commit/f718270b12ebb97f4dc0cf660794cc8fa3b2d0c0) | Load the optional compiler plugin early and warm QSA prefill and GDN commit before capture. | Draft · [Tests gated](https://github.com/sgl-project/sglang/actions/runs/52910712476/job/163807400495) | Compare cold and warm builds, first-request latency, graph state and plugin absence. |
| [#63492](https://github.com/sgl-project/sglang/pull/63492) [`ba303a5dd6`](https://github.com/sgl-project/sglang/commit/ba303a5dd6f4a1f78e9ded600dea5dfa1e723a25) | Stage the official AITER parent for both gfx1250 ROCm images. | Draft · Pin provisional | Replace the provisional pin with the accepted integrated SHA and validate both builds and Scout workloads. |
| [#63493](https://github.com/sgl-project/sglang/pull/63493) [`8d15b60e04`](https://github.com/sgl-project/sglang/commit/8d15b60e045b7352c40b969ddf6c7ad8f722c009) | Document an experimental MI455X TP1 launch and four AgentX concurrency profiles. | Draft · [Preview pending](https://github.com/sgl-project/sglang/pull/63493#issuecomment-8245514628) | Check startup, quality, actual acceptance and matched performance. Record image digests and obtain a preview. |

## Proposed validation windows

| Window | Resource estimate | Evidence required |
|---|---|---|
| 1 · Isolated fixes | 4 GPU-hours | Alternate both projection widths in both orders. Check Mamba D2H bytes with the forward barrier on and off. |
| 2 · Bring-up | 5 GPU-hours | Prove alignment, Quark layout, cache and QSA dispatch using a small serving configuration. |
| 3 · MoE and GEMM | 6 GPU-hours | Compare route IDs, weights, scales, padded widths and GEMM selection with separate and integrated launches. |
| 4 · Attention and model | 6 GPU-hours | Check GDN, QSA, hyperconnection, PLE, MTP and sampling against reference outputs. |
| 5 · System integration | 6 GPU-hours | Stress host copies and recovery, compare queue fairness and verify startup and warmup. |
| Quality | 6 GPU-hours per profile | Use natural acceptance. Run 1,319 GSM8K examples, 50 retrieval cases and 400 forced eviction pairs. |
| Performance | 3 GPU-hours per paired comparison | Match the model, trace, seed, memory, serving parameters and instrumentation. Report variability and effective dispatch. |

The first five windows total 27 GPU-hours of initial screening on a single device. Builds, retries, portability testing and optional low-concurrency plugin work have separate costs. Stop on unexplained output changes, invalid state reuse, hangs or missing path coverage.

For fixed totals, [#50956](https://github.com/sgl-project/sglang/pull/50956) supplies additive per-rank options. Preserve **289 GB** with 218 GB for KV and 71 GB for Mamba, or **450 GB** with 340 GB for KV and 110 GB for Mamba. Leave additional memory for offloaded embeddings, loading and process overhead. The large profile needs approximately 600 GB of free host memory for one server. Keep the high-concurrency comparison free of the optional monokernel plugin.

## Open coordination work

| Area | Follow-up |
|---|---|
| Ranking | Compare [#63466](https://github.com/sgl-project/sglang/pull/63466) with the prompt-only work in [#54923](https://github.com/sgl-project/sglang/pull/54923) and the resumable matcher in [#55871](https://github.com/sgl-project/sglang/pull/55871). Check eviction and fairness before considering a default change. |
| Cache | Review duplicate LRU behavior with [#56511](https://github.com/sgl-project/sglang/pull/56511) and sizing changes in [#56513](https://github.com/sgl-project/sglang/pull/56513). Apply the additive sizing semantics already merged in [#50956](https://github.com/sgl-project/sglang/pull/50956). |
| QSA | Reconcile [#63486](https://github.com/sgl-project/sglang/pull/63486) with [#51915](https://github.com/sgl-project/sglang/pull/51915) and [#56050](https://github.com/sgl-project/sglang/pull/56050). Check prefill synchronization against [#63053](https://github.com/sgl-project/sglang/pull/63053) and FP8 store coverage against [#57820](https://github.com/sgl-project/sglang/pull/57820). |
| Selection and startup | Compare the wave selector with [#10411](https://github.com/ROCm/aiter/pull/10411) and account for the merged warmup and loader changes in [#62699](https://github.com/sgl-project/sglang/pull/62699) and [#62283](https://github.com/sgl-project/sglang/pull/62283). |
| Review lifecycle | Recheck the [SGLang idle PR rules](https://github.com/sgl-project/sglang/blob/6c72b02e581f7a0fa975baadfb2323b413ec9b89/.github/workflows/close-stale-prs.yml) before each batch. Eligible drafts can close after more than 21 idle days. The quota rule can apply sooner when a contributor without write access has more than five open PRs and all are idle for at least seven days. |

## Evidence and updates

The composed AITER tree was checked against [`64f6ee4b3496`](https://github.com/ROCm/aiter/commit/64f6ee4b3496b8904b30c0a792f13d43ef7d1512). The SGLang tree used [`6c72b02e581f`](https://github.com/sgl-project/sglang/commit/6c72b02e581f7a0fa975baadfb2323b413ec9b89). These are assembly bases. This documentation PR targets [Xiaobo’s `mi455_qwen38` branch](https://github.com/xiaobochen-amd/sglang/tree/mi455_qwen38), the same branch used for fork PR #83.

This is a manual snapshot. At each revision, compare the latest head with the reviewed head, refresh the PR state and latest failing job, and record the test environment and evidence on the upstream PR. Update the corresponding row and the fork PR summary. Count a merge only after the upstream PR reports it.
