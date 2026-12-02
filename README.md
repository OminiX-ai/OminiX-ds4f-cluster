# OminiX DS4F Cluster

DeepSeek V4.1 Flash inference on Apple silicon using the Rust MLX bindings,
Metal kernels and JACCL tensor parallelism. The server exposes
OpenAI-compatible completion endpoints.

See the [runtime build and launch guide](deepseek-v41-mlx/README.md). The
workspace includes the MLX C bridge used for named distributed groups and
the Rust bindings from OminiX-MLX. Model weights and compiled MLX artifacts
are separate dependencies. The tested cluster used four M5 Ultra Macs with
the model sharded across all four.

## Benchmarks (4× Mac Studio M5 Ultra, TP4 over Thunderbolt 5 JACCL RDMA)

**Hardware & Serving Setup:** 4× Mac Studio M5 Ultra (256 GB unified memory, 80 GPU cores, 2 TB NVMe SSD each), serving `DeepSeek-V4.1-Flash-1017-oQ4e-ngram-mtp` with TP4 JACCL RDMA, DSpark 3-stage speculative decoding, sharded in-RAM Engram (`45.78 GiB/Mac`), and restart-persistent L2 NVMe KV cache (`kv_disk`, `512 GB/Mac` true-LRU).

### Official AgentX 16-Lane Benchmark (240 s Window, Cold Cache Start)

| Metric | `e19` | `e20` | `e21` | `e22` (R1 / R2) | **`e23` (Latest)** | `e23` vs `e19` |
|---|---:|---:|---:|---:|---:|---:|
| **Output Token Throughput** | `207.39 tok/s` | `222.70 tok/s` | `228.50 tok/s` | `224.27 / 226.64` | **`240.31 tok/s`** | **`+15.87%`** |
| **Active Decode Throughput (avg / p50 / p90)** | `215.1 / — / 304.7` | `231.8 / 263.2 / 337.1` | `236.9 / 252.5 / 340.6` | `235.7–237.5 / 263–270` | **`239.99 / 265.23 / 354.91 tok/s`** | **`+11.6%` avg / `+16.5%` p90** |
| **Per-User Output tok/s (avg / p50 / p10)** | `—` | `55.54 / 49.03 / —` | `58.56 / 50.95 / 38.68` | `65.25–66.50 / 60.6–61.1 / 38.0–39.0` | **`66.82 / 61.75 / 44.52`** | `+14.1%` avg / `+21.2%` p50 vs `e21` |
| **Inter-Token Latency (avg / p50 / p90)** | `— / — / 26.84 ms` | `20.69 / 20.40 / 29.72 ms` | `19.12 / 19.63 / 25.86 ms` | `16.89–17.72 / 16.4–16.5 / 25.7–26.3 ms` | **`16.84 / 16.20 / 22.46 ms`** | **`-16.3%` p90** (`-17.5%` p50 vs `e21`) |
| **Time to First Token (avg / p50 / p90)** | `759 / 379 / 1,837 ms` | `688 / 304 / 1,614 ms` | `758 / 336 / 1,675 ms` | `670–734 / 277–358 / 1,617–1,697 ms` | **`727.9 / 314.8 / 1,810.5 ms`** | **`-4.1%` avg / `-16.9%` p50** |
| **Request Latency (avg) / Requests / Errors** | `—` / `—` / `0%` | `14,301 ms` / `77` / `0%` | `13,466 ms` / `78` / `0%` | `11,889–12,056 ms` / `80` / `0%` | **`11,790 ms` / `81` / `0.00%`** | `-12.4%` latency vs `e21` |
| **Engine Step / Draft / Peak MLX RAM** | `—` | `—` | `31.78 ms` / `—` / `122.1 GB` | `30.32 ms` / `2.50 ms` / `122.2 GB` | **`30.12 ms` / `2.37 ms` / `121.6 GB`** | `0` slow steps, `95.96%` cache hit |

### Controlled 73K-Context Decode ABBA (`e23` vs `e22` / `e21`)

| Workload (73K Cached Prefix) | `e21` | `e22` | **`e23`** | `e23` vs `e22` | Notes |
|---|---:|---:|---:|---:|---|
| **1-stream Decode (`T=0.0`)** | `125.24 / 128.15` (`T=1`) | `127.86 / 132.24` | **`129.82 / 134.15 tok/s`** | **`+1.54%` wall / `+1.45%` own** | 100% SHA-256 bit-exact |
| **5-stream Decode (`T=0.0`)** | `277.80 / 296.83` (`T=1`) | `288.31 / 314.19` | **`294.41 / 322.99 tok/s`** | **`+2.12%` wall / `+2.80%` own** | Peak `299.35 / 325.91`, `p90g -0.95 ms` |
| **6-stream Decode (`T=0.0` / `T=1.0`)** | `291.83 / 313.52` | `299.99 / 329.87` · `293.49 / 316.95` | **`316.76 / 343.21` · `305.05 / 330.81`** | **`+5.59% / +4.05%`** (`T=0`) · **`+3.94% / +4.37%`** (`T=1`) | Peak **`317.62` wall / `346.63` own**, `0` JIT stalls |
| **4-stream 73K Python Edits (`T=0.0`)** | `408.55 / 455.90` | `417.49 / 467.15` | **`442.51 / 491.36`** (peak **`453.11`**) | **`+6.02%` wall / `+5.18%` own** | `ast_ok=4/4`, 100% SHA-256 bit-exact, `-2.0 ms/step` |

### Multi-User Long-Lived L2 Local NVMe SSD KV Cache (`kv_disk`, True Cold `F_NOCACHE`)

DeepSeek-V4.1's compressed MLA KV costs only `~3.4–3.8 KB/token` (`86×` smaller than dense GQA models), enabling fast local NVMe persistence with zero decode slowdown (`between steps: 6.50 ms` while persisting 100 AgentX sessions = `25 GB/Mac`):

| Multi-User Scenario | RAM-Only / Sync | **`e23b` (`kv_disk` + Prefetch + Evict-Save + True-LRU)** | Gain |
|---|---|---|---|
| **10-User RAM Spill (64K–80K tok/user, ~674K total)** | `7,935.3 ms` avg TTFT | **`421.4 ms` avg TTFT** (`3.4–6.9 GB/s/Mac` = `13.4–27.5 GB/s` cluster) | **`18.83×` faster TTFT** |
| **Cross-Restart 4-User Concurrent Burst** | `~30+ s` cold prefill | **`2.49 s` total wall** (`97.0%` prefix cache hit) | **`~12×` faster recovery** |
| **73K Python Edit Cold-NVMe Restore** | `~7,500 ms` cold prefill | **`58.5 ms` TTFT** (100% SHA-256 bit-exact vs RAM) | **`~130×` faster TTFT** |
| **Concurrent 4×73K Decoders + 3 Cold-NVMe Arrivals** | `38–64 ms` sync restore stall | **`9.6–19.4 ms` (`kv_disk_prefetch=1`)** (`11–26 GB/s/Mac` effective) | **`2.14×–2.20×` lower stall** (active ITL `p99 -19 ms`, `max -24 ms`) |
| **Cluster-Synchronized SSD Eviction (`e23b`)** | Per-rank FIFO (`256 GB/Mac`) | **`Op::EvictDisk` true-LRU + touch-on-hit + superseded-first (`512 GB/Mac`)** | `0` orphaned shards across `ms001`–`ms004` |

### Key Optimization Waves (`e20`–`e23b`)
- **`e20`:** Sharded in-RAM Engram (`45.78 GiB/Mac`, `-99%` host wait), sharded group Markov drafting, lossless maximal-coupling ratio verification (`spec_ratio=1`), adaptive single & group copy drafting.
- **`e21`:** Eliminated duplicate `kv16` copy (`no_kv16=1`), single-pass 16-row NAX `wq_b` & `lm_head`, fused single-pass ratio verify kernels, calibrated `copy_v2`, ancestor-first RAM cache pruning (`-17.4 GB/Mac` peak).
- **`e22`:** L2 restart-persistent NVMe KV cache (`kv_disk=1`), Split-K `SK=8` NAX `in_proj`, single-pass NAX `wo_b`, Split-K NAX router gate (`gate_rows=3`), single-launch long-context Top-K (`topk_whole_bpt=8`), and `RM=8|16` bucketed compilation (`0` runtime JIT stalls).
- **`e23` / `e23b`:** Split-K NAX shared expert with fused `shared_swiglu + act_quant` (`shared_nax=5`), Split-K `SK=4` NAX `wq_b` (`wq_b_sk=1`), scoped group/draft `in_proj_nax=3`, NAX `engram.wkv`, 3× `ds.main_proj` loop-hoist fix, zero-stall async NVMe prefetch (`kv_disk_prefetch=1`), save-before-evict (`kv_disk_evict_save=1`), and cluster-synchronized true-LRU `Op::EvictDisk` (`512 GB/Mac` default).

The source is based on the DeepSeek runtime from OminiX-MLX. See the
[third-party notices](deepseek-v41-mlx/THIRD_PARTY_NOTICES.md) and the
licenses in this repository.
