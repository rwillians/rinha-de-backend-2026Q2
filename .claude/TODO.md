# Rinha 2026 Q2 — Pure Rust, target final_score = 6000

Target: p99 ≤ 1ms, 0 errors, 0 FP/FN, 0.96 vCPU / 350 MiB budget.

## Phase 1 — Workspace + offline index build

- [ ] Cargo workspace: `crates/build_index`, `crates/server`, shared `crates/index` for on-disk format.
- [ ] `build_index` binary:
  - [ ] Streaming decompress + parse `data/references.json.gz` (3M records).
  - [ ] Compute per-dim quantization scale (cover sentinel `-1` and `[0,1]`); store as i8.
  - [ ] K-means: k=4096, k-means++ init on a sample, ~12 Lloyd iters, parallel assign (rayon).
  - [ ] Sort vectors by assigned cell; emit SoA layout (14 contiguous i8 arrays of N).
  - [ ] Pack labels: 1 bit per record.
  - [ ] Output `data/index.bin` with header (magic, dims, n, k, per-dim scale), centroids (i16), cell offsets, SoA dims, labels.
- [ ] Sanity-check: load index and verify top-5 distances for a few example payloads against naive scan.

## Phase 2 — Server skeleton (monoio + Unix socket)

- [ ] `server` binary on `monoio` with `io_uring`.
- [ ] `mmap` `data/index.bin` at boot; zero-copy slices.
- [ ] Bind Unix socket from `RINHA_SOCKET` env; chmod 0666.
- [ ] Hand-rolled HTTP/1.1: keep-alive, no allocations on hot path, fixed response buffers.
- [ ] Routes:
  - [ ] `GET /ready` → `200 OK` with empty body.
  - [ ] `POST /fraud-score` → parse → vectorize → scan → JSON response.

## Phase 3 — Vectorize + scan

- [ ] JSON extractor: single pass over body, pull only the fields we need (amount, installments, requested_at, mcc, merchant.id, customer.{avg_amount, tx_count_24h, known_merchants}, terminal.{is_online, card_present, km_from_home}, merchant.avg_amount, last_transaction.{timestamp, km_from_current}).
- [ ] Vectorize → 14× f32 in [-1, 1] per CONTEXT.md §4 (real field names from `example-payloads.json`).
- [ ] Quantize query to i8 using the same per-dim scale as index.
- [ ] Centroid scan: L2 over 4096 centroids, partial-sort top-N probes.
- [ ] Cell scan with i8 SIMD inner loop; maintain top-5 in scalar.
- [ ] Decision: count frauds in top-5; `approved = frauds < 3`.

## Phase 4 — AVX2 SIMD inner loop

- [ ] Target `x86_64-unknown-linux-gnu` with `+avx2`.
- [ ] 14 dims × 32 i8 lanes per iter → 32 candidate vectors per outer step.
- [ ] Use `_mm256_sub_epi8` → widen → `_mm256_madd_epi16` → accumulate i32 lanes.
- [ ] Vertical reduction per 32-lane block, then scalar top-5 update for any candidate beating the current worst.

## Phase 5 — Recall tuning

- [ ] Calibration tool: for every `data/test-data.json` entry, compare IVF result vs naive top-5.
- [ ] Tune `default_probe` so recall@5 = 100%.
- [ ] Adaptive: if rank-5 squared distance is within ε of the next-cell upper bound, expand probe set; widen until safe.

## Phase 6 — Containerization

- [ ] Multi-stage `Dockerfile` (rust:slim builder → `gcr.io/distroless/cc-debian12` runtime), `linux/amd64`.
- [ ] Bake `data/index.bin` into the image.
- [ ] `compose.yml`: add shared `/sockets` tmpfs volume across api-01, api-02, haproxy.
- [ ] `haproxy.cfg`: TCP mode, round-robin to two Unix-socket backends, expose `:80`.

## Phase 7 — Run + iterate

- [ ] `./test.sh` produces `data/results.json`.
- [ ] Tune until: p99 ≤ 1ms, 0 errors, 0 FP/FN, final_score = 6000.

## Review

(to fill in after Phase 7)
