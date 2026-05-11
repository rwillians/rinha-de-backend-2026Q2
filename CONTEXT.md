# RINHA — Competition reference (synthesized for Claude)

Source: https://github.com/zanfranceschi/rinha-de-backend-2026 (docs/en/*.md, fetched 2026-05-12).
This file is the single source of truth I should consult before reasoning about the spec.
Re-fetch the upstream docs if anything here looks stale.

---

## 1. The task

Build an HTTP fraud-detection API.

Pipeline per request:
1. Receive a transaction JSON payload.
2. Vectorize it into a **14-dimensional feature vector** (see §4).
3. Find the **top-5 nearest neighbors** in `references.json.gz` (3M labeled vectors) by **Euclidean distance** over all 14 dims.
4. Compute `fraud_score = n_frauds_in_top_5 / 5` → one of `{0.0, 0.2, 0.4, 0.6, 0.8, 1.0}`.
5. Decision: `approved = fraud_score < 0.6` (so denial requires **≥ 3 frauds in top-5**).

Approximate ANN (LSH, HNSW, IVF, etc.) is explicitly allowed. Pre-processing the dataset
into any artifact / index during the build is allowed.

---

## 2. API

**Port: 9999** (load balancer inbound; bridge network mode).

| Method | Path           | Notes                                                                |
| :----- | :------------- | :------------------------------------------------------------------- |
| GET    | `/ready`       | Returns 2xx when the service is healthy and ready for the load test. |
| POST   | `/fraud-score` | Body = transaction JSON; response = `{approved, fraud_score}`.       |

Response schema:
```json
{ "approved": true, "fraud_score": 0.4 }
```
- `approved`: boolean.
- `fraud_score`: number in `[0.0, 1.0]` (in practice one of the six discrete values above).

Request payload fields (used by the 14-dim vectorization):
- transaction: `amount`, `installments`, `requested_at` (ISO-8601 UTC), `mcc`, `merchant_id`
- customer: `avg_amount`, `tx_count_24h`, `known_merchants` (list)
- terminal: `is_online`, `card_present`, `km_from_home`
- merchant: `avg_amount`
- `last_transaction`: `{requested_at, km_from_terminal}` or `null`

See `priv/data/example-payloads.json` for concrete shapes.

---

## 3. Architecture & resource budget

**Hard limits across ALL services combined:**
- **1.00 vCPU**
- **350 MiB memory**
- Linux/amd64 only (arm64-only images are the #1 listed common mistake).
- `bridge` network mode; `host` and `privileged` forbidden.
- All Docker images must be **public**.

**Topology:** ≥ 1 load balancer + ≥ 2 API instances, **round-robin only**.
The LB MUST NOT do business logic — no payload inspection, no conditionals,
no early HTTP responses. It just forwards.

Diagram:
```
client → load balancer → api 1
                       → api 2
```

Current local layout (compose.yml — at the resource ceiling):
- `api-01`: 0.4 vCPU / 160 MiB — Bandit on `:9999`, NIF + IVF index loaded at boot
- `api-02`: 0.4 vCPU / 160 MiB — same
- `haproxy`: 0.2 vCPU / 30 MiB — TCP round-robin, exposes `:9999` externally → backends `api-XX:9999`

Architecture (this repo, as of 2026-05-12):
- **BEAM** handles HTTP + JSON + tuple-to-binary marshalling.
- **Rust NIF** (`native/rinha_scan/`, exposed as `Rinha.Scan`) owns the
  IVF index in a `OnceLock` and runs the entire fraud-scan hot path.
- **Index artifact** (`priv/data/ivf.bin`, ~87.7 MB): k-means with k=4096,
  8-chunk SoA-per-dim i16 blocks at scale 0.0001, transposed centroids.
  Built offline by `cargo run --release --bin build_index`.
- **Query path**: BEAM vectorize → 56-byte binary → NIF → IVF centroid
  distance over all 4096 cells → fast 5-probe → adaptive 24-probe
  fallback when n_frauds ∈ {2, 3} (i.e. right at the 0.6 boundary).

---

## 4. Vectorization (DETECTION_RULES — source of truth)

`clamp(x)` = `min(max(x, 0.0), 1.0)`. Dimensions 5 & 6 use sentinel `-1` when `last_transaction` is null.

| Idx | Feature              | Formula                                                |
| --: | :------------------- | :----------------------------------------------------- |
|   0 | amount               | `clamp(transaction.amount / 10000)`                    |
|   1 | installments         | `clamp(transaction.installments / 12)`                 |
|   2 | amount_vs_avg        | `clamp((transaction.amount / customer.avg_amount) / 10)` |
|   3 | hour_of_day          | `hour(requested_at) / 23` (UTC, 0–23)                  |
|   4 | day_of_week          | `dow(requested_at) / 6` (Mon=0 … Sun=6)                |
|   5 | minutes_since_last   | `clamp(minutes / 1440)` — else `-1`                    |
|   6 | km_from_last_tx      | `clamp(km / 1000)` — else `-1`                         |
|   7 | km_from_home         | `clamp(terminal.km_from_home / 1000)`                  |
|   8 | tx_count_24h         | `clamp(customer.tx_count_24h / 20)`                    |
|   9 | is_online            | `1` if online else `0`                                 |
|  10 | card_present         | `1` if present else `0`                                |
|  11 | unknown_merchant     | `1` if `merchant_id ∉ customer.known_merchants` else `0` |
|  12 | mcc_risk             | lookup `mcc_risk.json`, **default 0.5**                |
|  13 | merchant_avg_amount  | `clamp(merchant.avg_amount / 10000)`                   |

**Gotchas (sources of off-by-one):**
- `hour_of_day` divides by **23** (not 24).
- `day_of_week`: Monday is 0, Sunday is 6, divide by 6.
- `-1` is a true sentinel — it sits *outside* `[0,1]` deliberately so null-history rows cluster
  away from valid ranges in vector space. Do NOT remap it to 0.

---

## 5. Reference dataset (`resources/` in upstream; `priv/data/` locally)

- **`references.json.gz`** — 3,000,000 records, each `{vector: [f×14], label: "fraud" | "legit"}`.
  ~16 MB gzipped, ~284 MB uncompressed.
- **`mcc_risk.json`** — 10 MCC entries, values in `[0.0, 1.0]`. Default 0.5 when MCC not listed.
- **`normalization.json`** — 7 constants (e.g. `max_amount: 10000`, `max_minutes: 1440`). Mostly redundant with §4.
- All three files are **static** for the duration of the test → pre-process freely.

Test ground truth is generated by exhaustive **k-NN, k=5, Euclidean** over the same dataset.
This is the only oracle. Mismatching its top-5 ranking → FP/FN.

---

## 6. Scoring (EVALUATION)

Constants (k6 also encodes them — `test/test.js`):
- `K = 1000`, `T_max = 1000 ms`, `p99_MIN = 1 ms`, `p99_MAX = 2000 ms`
- `β = 300`, `ε_MIN = 0.001`, `failure_rate_cutoff = 15%`
- Weighted errors: `E = 1·FP + 3·FN + 5·Err`  ← **FN costs 3×, HTTP error costs 5×**
- `ε = E / N`, clamped from below at `0.001`

**Latency score:**
```
if p99 > 2000ms → score_p99 = -3000        (CUT)
else            → score_p99 = 1000 · log10(1000 / max(p99, 1))
```
Ceiling +3000 at `p99 ≤ 1 ms`.

**Detection score:**
```
if failure_rate > 15% → score_det = -3000  (CUT)
else                  → score_det = 1000 · log10(1/ε) − 300 · log10(1+E)
```

**Final:** `final_score = score_p99 + score_det`, range `[-6000, +6000]`.

k6 load profile (`test/test.js`): `ramping-arrival-rate`, ramps **1 → 900 req/s over 120 s**,
`preAllocatedVUs=100`, `maxVUs=250`, request `timeout=2001 ms`. Single dataset pass —
`iterationInTest` indexes into `test-data.json`.

In the local labeling convention (`test/test.js`): `fp_count` = legit denied,
`fn_count` = fraud approved. (Matches `expected_approved` semantics.)

---

## 7. Submission

- **License: MIT.**
- Two branches required:
  - `main`: source code + project files.
  - `submission`: **only** `docker-compose.yml`, configs/static artifacts, and `info.json`.
    No source. Containerization must exist on `submission`.
- Add `./participants/<github-username>.json` (PR to the rinha repo) with `id` + repo URL.
- `info.json` fields: name, socials, tech stack, `open_to_work` flag.
- Preview runs: open a GitHub issue titled `rinha/test [optional submission id]`, unlimited.
- Final run: a single official evaluation at the end, with harsher load than previews.
- Eval hardware: **Mac Mini Late 2014, Ubuntu 24.04, 2.6 GHz, 8 GB RAM, 1 TB storage.**

Forbidden:
- LB that performs fraud-detection logic.
- Using `test-data.json` (or any test payload) for fraud lookup. ← Disqualifying.
- Hiding code from other participants (must stay public).

---

## 8. Optimization implications for this project

- **Latency target**: each `~10× drop in p99` is worth ~+1000 points. p99 ≤ 1 ms → +3000.
  Current main is ~2.5 ms → ~+2600. Going below 1 ms only buys +400 max → not worth large detection regressions.
- **Detection math**: with `N=54100`, `E=1841` gives ε ≈ 0.034 → ~+469 from rate term, −980 from
  absolute penalty, net ~−500. **One FN costs 3× one FP**, so prefer over-denying ties.
- **FN > FP cost**: when in doubt at the 0.6 boundary (top-5 = exactly 3 frauds vs 2 frauds), denying is cheaper than approving.
- **`http_errors` count 5×** and also feed `failure_rate`. A handful of timeouts can trigger the 15 % cut → −3000.
  The 2001 ms client timeout is the trip wire.
- **Memory budget**: int8 features ≈ 42 MB (3M × 14). int16 ≈ 84 MB. float32 ≈ 168 MB.
  With 160 MiB per API container, int16 fits; float32 does not. (Index header / LSH tables eat into it too.)
- **Top-5 ranking, not classification**: a near-tie at rank 5 vs 6 can flip 1 fraud in/out of the top-5
  and move the score by 0.2 — past the 0.6 threshold for some inputs. This is where quantization noise hurts.
