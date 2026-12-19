<p align="center">
  <img src=".github/logo.svg" alt="falcon512-avx512" width="760"/>
</p>

<p align="center">
  <strong>Pure-Rust 8-way AVX-512 batch Falcon-512 / FN-DSA-512 signature verifier for post-quantum Solana</strong>
</p>

---

**`falcon512-avx512`** is a zero-C-FFI, pure-Rust AVX-512 batch verifier for **Falcon-512 / FN-DSA-512** (`n = 512`, `q = 12289`, 897-byte public keys, 666-byte signatures), engineered as the companion crate to [`mldsa-avx512`](https://github.com/hzpwe/mldsa-avx512) for post-quantum Solana validator `sigverify` pipelines.

It achieves **1.23M verifications/sec from cold raw wire bytes** and **1.49M verifications/sec with cached public keys** on 8 Intel Xeon cores — **3.18x–3.59x faster** than Thomas Pornin's AVX2-accelerated [`fn-dsa`](https://crates.io/crates/fn-dsa) reference crate — with **100% bit-exact parity** verified across official FN-DSA-512 KATs and **1,000,000 differential fuzz cases (0 divergences)**.

---

## Benchmarks

Measured on an 8-core Intel Xeon (`avx512f`, `avx512bw`, `avx512vl`, `avx512dq`), `rustc 1.100.1`, batch of **4,096** signatures over 256-byte messages, asserting `results.iter().all(|&x| x)` inside every timed loop:

### Single-Core (1 thread)

| Implementation | Throughput | Latency | vs `fn-dsa` (raw) | vs `fn-dsa` (pre) |
|---|---:|---:|---:|---:|
| `fn-dsa 0.4.0` (raw wire bytes) | 50,202 sigs/s | 19.920 us/sig | 1.00x | 0.84x |
| `fn-dsa 0.4.0` (pre-decoded `VerifyingKey512`) | 59,647 sigs/s | 16.765 us/sig | 1.19x | 1.00x |
| `falcon512-avx512` scalar (raw) | 55,517 sigs/s | 18.012 us/sig | 1.11x | 0.93x |
| `falcon512-avx512` single AVX-512 (raw) | 103,988 sigs/s | 9.616 us/sig | 2.07x | 1.74x |
| **`falcon512-avx512` 8x-batch AVX-512 (raw)** | **177,047 sigs/s** | **5.648 us/sig** | **3.53x** | **2.97x** |
| **`falcon512-avx512` 8x-batch AVX-512 (`PreparedPublicKey`)** | **214,398 sigs/s** | **4.664 us/sig** | **4.27x** | **3.59x** |

### Multi-Core (8 threads, Rayon)

| Implementation | Throughput | Latency | vs `fn-dsa` (raw) | vs `fn-dsa` (pre) |
|---|---:|---:|---:|---:|
| `fn-dsa 0.4.0` + Rayon (raw wire bytes) | 386,916 sigs/s | 2.585 us/sig | 1.00x | 0.84x |
| `fn-dsa 0.4.0` + Rayon (pre-decoded) | 460,161 sigs/s | 2.173 us/sig | 1.19x | 1.00x |
| **`falcon512-avx512` 8x-batch + Rayon (raw)** | **1,228,735 sigs/s** | **0.814 us/sig** | **3.18x** | **2.67x** |
| **`falcon512-avx512` 8x-batch + Rayon (`PreparedPublicKey`)** | **1,491,267 sigs/s** | **0.671 us/sig** | **3.85x** | **3.24x** |

---

## Architecture

- **8-Way AVX-512 `SHAKE256` (`src/keccak_avx512.rs`):**
  - 8 independent 1600-bit Keccak sponges packed into 25 `__m512i` (`zmm`) lanes using `vpternlogq` (`0x96` / `0xD2`) and `vprolq`.
  - Runs `SHAKE256(pk)`, `mu = SHAKE256(hashed_pk || 0x00 || len(ctx) || ctx || msg)`, and lockstep `hash_to_point(nonce || mu)` across 8 signatures simultaneously.
  - Lockstep squeezing (`while counts.iter().any(|&c| c < 512)`) with inactive lanes pre-marked at `512` so invalid lanes never trigger extra permutations or corrupt neighbor lanes.
- **32-Lane AVX-512 16-bit Montgomery NTT/INTT (`src/ntt_avx512.rs`, `avx512bw`):**
  - All 512 coefficients fit in **16 `zmm` registers** (`16 × 32 × i16`) for the entire forward NTT -> pointwise multiply -> inverse NTT -> norm-check pipeline with zero stack spills.
  - 4-instruction signed 16-bit Montgomery multiplication (`vpmulhw`, `vpmullw`, `vpmulhw`, `vpsubw`) using precomputed `zeta * q^{-1} mod 2^16`.
  - Vectorized L-infinity (`|s1[i]| <= 840`) and squared L2 norm (`||s1||^2 + ||s2||^2 <= 34,034,726`) via `vpmaddwd` (`_mm512_madd_epi16`).
- **Runtime Dispatch & Portability:**
  - Automatically checks `avx512f && avx512bw` at runtime and falls back to a bit-exact portable scalar implementation on ARM / Apple Silicon / older x86 CPUs.
  - Zero C FFI, zero external runtime crypto dependencies (`rayon` is optional).

---

## Quick Start

```rust
use falcon512_avx512::{
    verify, verify_batch, verify_batch_par, verify_prepared_batch_par,
    PreparedPublicKey, PreparedVerifyItem, VerifyItem,
};

// Single signature verification (raw wire bytes)
let ok = verify(&pk, &msg, &sig);

// 8-way AVX-512 batch verification (raw wire bytes, 1-core or Rayon multi-core)
let items: Vec<VerifyItem<'_>> = vec![VerifyItem::new(&pk, &msg, &sig)];
let results = verify_batch(&items);
let results_par = verify_batch_par(&items);

// Cached public key batch verification (skips pubkey decode & SHAKE256(pk))
let prep = PreparedPublicKey::from_bytes(&pk).expect("valid FN-DSA-512 pubkey");
let prep_items = vec![PreparedVerifyItem::new(&prep, &msg, &sig)];
let prep_results = verify_prepared_batch_par(&prep_items);
```

---

## Verification & Reproduction

```bash
# Run official FN-DSA-512 KATs, 64-key deterministic KATs, and AVX-512 vs scalar equivalence tests
cargo test --release

# Run 1,000,000 differential fuzzing cases against fn-dsa 0.4.0 (0 divergences)
RUSTFLAGS="-C target-cpu=native" cargo run --release --example difftest

# Reproduce benchmarks (4,096 signatures, 256B messages, 1-core and multi-core)
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench
```

### Self-Verification Summary

> Note: this is automated self-verification (KAT, differential fuzzing, and `objdump` inspection), not a third-party cryptographic audit.

- **Official KATs:** Passes Thomas Pornin's `fn-dsa 0.4.0` FN-DSA-512 KAT (`KAT_512_VK`, `KAT_512_MU`, `KAT_512_SIG`) + 64 deterministic keygen/sign/verify vectors across message lengths and domain contexts.
- **Differential Fuzzing:** **1,000,000 / 1,000,000** cases vs `fn-dsa 0.4.0` (250,387 valid + 749,613 mutated: bit flips in pubkeys/nonces/messages/contexts/Golomb-Rice bodies, non-zero padding, `-0` encodings, `>= 12289` pubkey coeffs, truncated/overlong inputs, mixed 8-lane batches) with **0 divergences**.
- **Assembly Verification:** `objdump -d` confirms **3,073 `zmm` AVX-512 instructions** (`172 vpternlogq`, `58 vprolq`, `60 vpmaddwd`, `vpmullw`/`vpmulhw` on `zmm`).
- **Compiler Cleanliness:** 0 warnings on debug and release builds; portable tests guard AVX-512 checks with `if has_avx512()`.

---

## License

MIT — Copyright (c) 2026 `hzpwe`.
