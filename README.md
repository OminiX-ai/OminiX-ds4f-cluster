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

**Hardware & Serving Setup:** 4× Mac Studio M5 Ultra (256 GB unified memory, 80 GPU cores, 2 TB NVMe SSD each), serving `DeepSeek-V4.1-Flash-1017-oQ4e-ngram-mtp` with TP4 JACCL RDMA, DSpark 3-stage speculative decoding, sharded in-RAM Engram (`45.78 GiB/Mac`), and a 3-tier **4× cluster-striped RAM + NVMe KV cache pool** (`L1` 14M hot tok → `L1.5` 128 GB unique striped RAM → `L2` 2.0 TB unique striped SSD).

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

### Multi-User Long-Lived 3-Tier Cluster-Striped RAM + NVMe KV Cache (`e24`, True Cold `F_NOCACHE`)

DeepSeek-V4.1's compressed MLA KV costs only `~3.4–3.8 KB/token` (`86×` smaller than dense GQA models) and is 100% bit-identical across all 4 TP4 ranks. `e24` stripes both parked host RAM (**L1.5**, `kv_ram_stripe=1`) and persistent NVMe (**L2**, `kv_disk_striped=1`) 4-ways across `ms001`–`ms004` and reconstructs on hit via single-shot Thunderbolt 5 JACCL `all_gather`:

| Multi-User Scenario | Baseline / Replicated (v1) | **`e24` (4× Cluster-Striped RAM + SSD over TB5 JACCL)** | Gain |
|---|---|---|---|
| **L2 SSD Capacity & Wear (6× 64K–80K sessions)** | `5,694.3 MB` (`1,424.9 MB/Mac`) | **`1,424.9 MB` (`357.5 / 355.8 MB/Mac`)** (`2.0 TB` unique KV = `~580–600M` tok at `512 GB/Mac`) | **`4.00×` unique SSD capacity & `4×` less SSD wear** |
| **L2 Cold `F_NOCACHE` NVMe Restore (64K–80K tok)** | `35.3–51.2 ms` (`4.2–6.1 GB/s`), avg TTFT `345.5 ms` (`code60k` `114.0 ms`) | **`16.0–35.3 ms` (`7.5–13.4 GB/s`)**, avg TTFT **`326.9 ms`** (`code60k` **`85.7 ms`**) | **Up to `2.2×` faster cold restore (`-18.6 ms` avg TTFT)**; 1.71-Gbit SHA-256 exact |
| **L1.5 4× Striped Parked RAM Pool (0 SSD I/O)** | Evicted straight to SSD (`~7,500 ms` cold prefill) | **Demote `1.3–3.8 ms`** (frees 75% RAM); **TB5 Promote `11.7–13.6 ms` (`15.9–18.2 GB/s`)**, avg TTFT **`328.8 ms`** | **`128 GB` unique parked RAM (`~36M` extra tok)**; `~640×` faster than cold prefill; 1.71-Gbit exact |
| **10-User RAM Spill (64K–80K tok/user, ~674K total)** | `7,935.3 ms` avg TTFT (RAM-only) | **`421.4 ms` avg TTFT** (L2 cold NVMe) / **`328.8 ms`** (L1.5 striped RAM) | **`18.8×–24.1×` faster TTFT** |
| **Concurrent 4×73K Decoders + 3 Cold-NVMe Arrivals** | `38–64 ms` sync restore stall | **`9.6–21.6 ms` (`kv_disk_prefetch=1` + 4× striped)** (`10–26 GB/s` effective) | **`2.1×` lower stall** at **1/4th SSD footprint** |
| **Cluster-Synchronized Eviction (`e23b` / `e24`)** | Per-rank FIFO (`256 GB/Mac`) | **`Op::EvictDisk` + `Op::EvictStripedRam` true-LRU + touch-on-hit + superseded-first** | `0` orphaned shards across `ms001`–`ms004` |

### `1× TP4` vs `2× TP2` High-Concurrency Comparison (`e24` / `e24b` on 4× Mac Studio M5 Ultra)

Comparing a single **4-Mac TP4 group** (`ms001`–`ms004`) against **two independent 2-Mac TP2 pairs** (`ms001+ms002` & `ms003+ms004`) behind a sticky prefix-aware gateway (`GW_MIRROR=0`, `GW_COST_ROUTING=1`, `e24b` per-layer stock expert release freeing `96.3 GB/Mac` during load, `DSV41_WIRED=fit`, `0 MB` swap):

#### Official AgentX High-Concurrency `C=32` (32 Agent Lanes, 240 s Window, Seed `20261124`)

| Metric (`C=32`) | `e24` `1× TP4` | **`e24b` `2× TP2`** | **`2× TP2` vs `1× TP4`** |
|---|---:|---:|---:|
| **Output Token Throughput** | `215.42 tok/s` | **`251.80 tok/s`** | **`+16.9%`** *(new cluster high!)* |
| **Active Decode Throughput (avg / p90 / p99)** | `215.6 / 348.6 / 451.3` | **`260.9 / 425.8 / 514.4 tok/s`** | **`+21.0%` avg / `+22.1%` p90** |
| **Per-User Decode tok/s (avg / p50 / p90)** | `36.4 / 35.3 / 45.7` | **`48.0 / 46.6 / 67.0 tok/s/u`** | **`+31.9%` avg / `+32.0%` p50 / `+46.6%` p90** |
| **Interactivity p75 / p90 (tok/s/u)** | `27.56` / `21.86` | **`31.22` / `22.51`** | **`+13.3%` p75 / `+3.0%` p90** |
| **Inter-Token Latency (avg / p50 / p90 / p99)** | `31.5 / 28.3 / 36.8 / 127.6 ms` | **`25.5 / 21.5 / 35.5 / 78.9 ms`** | **`-19.1%` avg / `-24.2%` p50 / `-38.2%` p99** |
| **Request Latency (avg / p50 / p99)** | `10,885 / 6,295 / 67,259 ms` | **`8,906 / 5,184 / 50,471 ms`** | **`-18.2%` avg / `-17.7%` p50 / `-25.0%` p99** |
| **TTFT (avg / p50 / p90)** | **`861 / 360`** / `2,324 ms` | `979 / 488` / **`1,857 ms`** | `+13.6%` avg / **`-20.1%` p90** |
| **Requests Completed / Errors / Cache Hit** | `168` / `0.00%` / **`96.65%`** | **`195`** / `0.00%` / `95.70%` | **`+16.1%` reqs**, `51.2% / 48.8%` pair balance |

#### Controlled 73K-Context Simultaneous In-Flight Sessions (`100%` Cache Hit, `T=1.0`)

| Simultaneous In-Flight 73K Sessions | `e24` `1× TP4` Wall / Per-User | **`e24b` `2× TP2` Wall / Per-User** | **`2× TP2` vs `1× TP4`** | TTFT p90 (`1× TP4` → `2× TP2`) |
|---:|---:|---:|---:|---|
| **1s (solo)** | **`107.4` / `110.3 tok/s`** | `86.5` / `90.1 tok/s` | `-19.5%` | `61 ms` → `116 ms` |
| **4s** | **`233.5`** / `64.4 tok/s` | `202.8` / **`70.0 tok/s` own** | `-13.1%` wall (`+8.7%` own) | `289 ms` → `1,272 ms` |
| **6s** | `286.1` / `52.6 tok/s` | **`300.4` / `55.1 tok/s`** | **`+5.0%`** | `434 ms` → **`317 ms` (`-27%`)** |
| **8s** | `306.6` / `41.2 tok/s` | **`348.2` / `47.3 tok/s`** | **`+13.6%`** (`+14.8%` per-user) | `605 ms` → **`401 ms` (`-34%`)** |
| **12s** | `279.8` *(8-slot ceiling)* | **`416.3 tok/s`** (`37.9/u`) | **`+48.8%`** | `6,738 ms` → **`612 ms` (`11.0×` faster)** |

**Layout Guidance:** Crossover is around **5–6 simultaneously in-flight requests** (≈ `C≥24–32` coding agent lanes or `60–120` interactive chat users). Use **`1× TP4`** for low-concurrency interactive speed (`1–4` active requests, fastest solo speed & full in-RAM Engram); use **`2× TP2`** for high-concurrency multi-session serving (`6–12+` simultaneous requests, `16` total slots, `+17%` to `+49%` higher throughput, and isolated prefill stalls).

### Key Optimization Waves (`e20`–`e24b`)
- **`e20`:** Sharded in-RAM Engram (`45.78 GiB/Mac`, `-99%` host wait), sharded group Markov drafting, lossless maximal-coupling ratio verification (`spec_ratio=1`), adaptive single & group copy drafting.
- **`e21`:** Eliminated duplicate `kv16` copy (`no_kv16=1`), single-pass 16-row NAX `wq_b` & `lm_head`, fused single-pass ratio verify kernels, calibrated `copy_v2`, ancestor-first RAM cache pruning (`-17.4 GB/Mac` peak).
- **`e22`:** L2 restart-persistent NVMe KV cache (`kv_disk=1`), Split-K `SK=8` NAX `in_proj`, single-pass NAX `wo_b`, Split-K NAX router gate (`gate_rows=3`), single-launch long-context Top-K (`topk_whole_bpt=8`), and `RM=8|16` bucketed compilation (`0` runtime JIT stalls).
- **`e23` / `e23b`:** Split-K NAX shared expert with fused `shared_swiglu + act_quant` (`shared_nax=5`), Split-K `SK=4` NAX `wq_b` (`wq_b_sk=1`), scoped group/draft `in_proj_nax=3`, NAX `engram.wkv`, 3× `ds.main_proj` loop-hoist fix, zero-stall async NVMe prefetch (`kv_disk_prefetch=1`), save-before-evict (`kv_disk_evict_save=1`), and cluster-synchronized true-LRU `Op::EvictDisk` (`512 GB/Mac` default).
- **`e24` / `e24b`:** 3-tier **4× Cluster-Striped RAM + SSD KV Cache Pool** over Thunderbolt 5 JACCL RDMA — L2 4× striped v2 `.kv` (`kv_disk_striped=1`, `4.00×` unique SSD capacity = `2.0 TB` / `~600M` tok, `16–35 ms` / up to `13.4 GB/s` cold restore) and L1.5 4× striped parked RAM (`kv_ram_stripe=1`, `32 GB/Mac` = `128 GB` unique cluster RAM / `~36M` extra tok, `11.7–13.6 ms` / up to `18.2 GB/s` TB5 `all_gather` promote, 0 SSD I/O), verified 100% bit-exact across 1.71-Gbit roundtrips; plus `e24b` anti-watchdog safety guards (`flock` single-instance lock, per-layer stock expert weight release saving `96.3 GB/Mac` load peak on TP2, early `DSV41_MLX_MEM_LIMIT_GB` & capped wired headroom).

## Architecture Decision Records (ADRs)
- [ADR 0001: Dynamic RDMA Networking, Discovery, Identity, and Routing](docs/adr/0001-rdma-dynamic-networking.md)

The source is based on the DeepSeek runtime from OminiX-MLX. See the
[third-party notices](deepseek-v41-mlx/THIRD_PARTY_NOTICES.md) and the
licenses in this repository.
