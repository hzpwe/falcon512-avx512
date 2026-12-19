#![allow(clippy::needless_range_loop)]
//! 1,000,000-case differential fuzzing harness comparing falcon512-avx512
//! (8-way AVX-512 batch + PreparedPublicKey batch + scalar) against fn-dsa 0.4.0.
//!
//! Run with:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release --example difftest

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use falcon512_avx512::verify_scalar::verify_scalar_with_ctx;
use falcon512_avx512::{
    has_avx512, verify_batch_into, verify_prepared_batch_into, PreparedPublicKey,
    PreparedVerifyItem, VerifyItem,
};
use fn_dsa::{
    signature_size, sign_key_size, vrfy_key_size, DomainContext, KeyPairGenerator,
    KeyPairGeneratorStandard, SigningKey, SigningKeyStandard, VerifyingKey, VerifyingKey512,
    FN_DSA_LOGN_512, HASH_ID_RAW,
};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

const TOTAL_CASES: usize = 1_000_000;
const CHUNK_SIZE: usize = 1000; // 1000 chunks x 1000 cases = 1,000,000
const BASE_POOL: usize = 64;

struct BaseCase {
    pk: Vec<u8>,
    msg: Vec<u8>,
    ctx: Vec<u8>,
    sig: Vec<u8>,
}

fn main() {
    let t0 = Instant::now();
    println!(
        "=== falcon512-avx512 1,000,000 Differential Fuzz Test (AVX-512: {}) ===",
        has_avx512()
    );

    let mut rng = ChaCha20Rng::seed_from_u64(0xD1FF_5120_F022_2026);
    let mut kg = KeyPairGeneratorStandard::default();
    let sk_len = sign_key_size(FN_DSA_LOGN_512);
    let vk_len = vrfy_key_size(FN_DSA_LOGN_512);
    let sig_len = signature_size(FN_DSA_LOGN_512);

    // Pre-generate 64 diverse valid (pk, ctx, msg, sig) base cases
    let mut pool = Vec::with_capacity(BASE_POOL);
    for i in 0..BASE_POOL {
        let mut sk = vec![0u8; sk_len];
        let mut vk = vec![0u8; vk_len];
        kg.keygen(FN_DSA_LOGN_512, &mut rng, &mut sk, &mut vk);
        let mut signer = SigningKeyStandard::decode(&sk).unwrap();

        let msg_len = match i % 8 {
            0 => 0,
            1 => 1,
            2 => 69,
            3 => 70,
            4 => 136,
            5 => 200,
            6 => 256,
            _ => 320,
        };
        let mut msg = vec![0u8; msg_len];
        rng.fill_bytes(&mut msg);
        let ctx: Vec<u8> = if i % 3 == 0 {
            Vec::new()
        } else {
            let len = (i % 32) + 1;
            let mut c = vec![0u8; len];
            rng.fill_bytes(&mut c);
            c
        };
        let mut sig = vec![0u8; sig_len];
        signer.sign(&mut rng, &DomainContext(&ctx), &HASH_ID_RAW, &msg, &mut sig);
        pool.push(BaseCase {
            pk: vk,
            msg,
            ctx,
            sig,
        });
    }

    let valid_count = AtomicUsize::new(0);
    let invalid_count = AtomicUsize::new(0);
    let divergences = AtomicUsize::new(0);

    let num_chunks = TOTAL_CASES / CHUNK_SIZE;
    (0..num_chunks).into_par_iter().for_each(|chunk_idx| {
        let mut lrng = ChaCha20Rng::seed_from_u64(0x9E37_79B9_7F4A_7C15 ^ (chunk_idx as u64));

        let mut pks = Vec::with_capacity(CHUNK_SIZE);
        let mut msgs = Vec::with_capacity(CHUNK_SIZE);
        let mut ctxs = Vec::with_capacity(CHUNK_SIZE);
        let mut sigs = Vec::with_capacity(CHUNK_SIZE);
        let mut ref_res = vec![false; CHUNK_SIZE];

        let mut local_valid = 0usize;
        let mut local_invalid = 0usize;

        for j in 0..CHUNK_SIZE {
            let base = &pool[lrng.gen_range(0..BASE_POOL)];
            let mut pk = base.pk.clone();
            let mut msg = base.msg.clone();
            let mut ctx = base.ctx.clone();
            let mut sig = base.sig.clone();

            // Diverse mutation mix:
            // 25% valid, 75% targeted corruptions across every parser & arithmetic boundary
            match lrng.gen_range(0..16u32) {
                0..=3 => {} // valid
                4 => {
                    // Single bit flip in signature Golomb-Rice body (often valid decode, fails norm)
                    let pos = lrng.gen_range(41..sig_len);
                    sig[pos] ^= 1 << lrng.gen_range(0..8);
                }
                5 => {
                    // Single bit flip in nonce
                    let pos = lrng.gen_range(1..41);
                    sig[pos] ^= 1 << lrng.gen_range(0..8);
                }
                6 => {
                    // Single bit flip in public key (header or 14-bit coeffs)
                    let pos = lrng.gen_range(0..vk_len);
                    pk[pos] ^= 1 << lrng.gen_range(0..8);
                }
                7 => {
                    // Force a 14-bit public key coefficient >= 12289 (e.g. 0x3FFF)
                    let pos = lrng.gen_range(1..vk_len - 1);
                    pk[pos] = 0xFF;
                    pk[pos + 1] = 0xFF;
                }
                8 => {
                    // Message mutation
                    if msg.is_empty() {
                        msg.push(lrng.gen());
                    } else {
                        let pos = lrng.gen_range(0..msg.len());
                        msg[pos] ^= 1 << lrng.gen_range(0..8);
                    }
                }
                9 => {
                    // Domain context mutation
                    if ctx.is_empty() {
                        ctx.push(0x01);
                    } else {
                        let pos = lrng.gen_range(0..ctx.len());
                        ctx[pos] ^= 1;
                    }
                }
                10 => {
                    // Corrupt trailing padding byte in signature (non-zero tail check)
                    sig[sig_len - 1] |= 1 << lrng.gen_range(0..8);
                }
                11 => {
                    // Corrupt signature header byte
                    sig[0] = lrng.gen();
                }
                12 => {
                    // Truncated or overlong signature / pk
                    if lrng.gen_bool(0.5) {
                        sig.pop();
                    } else {
                        sig.push(0);
                    }
                }
                13 => {
                    // Inject "-0" or out-of-range Golomb-Rice bytes (0x01 = sign 1, m_low 0, next bit 1 -> -0)
                    let pos = lrng.gen_range(41..sig_len - 2);
                    sig[pos] = 0x01;
                    sig[pos + 1] = 0x01;
                }
                14 => {
                    // Completely random signature body with valid header
                    lrng.fill_bytes(&mut sig[1..]);
                }
                _ => {
                    // Swap signature with another key's signature
                    let other = &pool[lrng.gen_range(0..BASE_POOL)];
                    sig = other.sig.clone();
                }
            }

            let ok = VerifyingKey512::decode(&pk)
                .map(|vk| vk.verify(&sig, &DomainContext(&ctx), &HASH_ID_RAW, &msg))
                .unwrap_or(false);
            if ok {
                local_valid += 1;
            } else {
                local_invalid += 1;
            }
            ref_res[j] = ok;
            pks.push(pk);
            msgs.push(msg);
            ctxs.push(ctx);
            sigs.push(sig);
        }

        // Verify via 8-way AVX-512 batch
        let items: Vec<VerifyItem<'_>> = (0..CHUNK_SIZE)
            .map(|j| VerifyItem::with_context(&pks[j], &ctxs[j], &msgs[j], &sigs[j]))
            .collect();
        let mut batch_res = vec![false; CHUNK_SIZE];
        verify_batch_into(&items, &mut batch_res);

        // Also cross-check scalar on every 16th item and PreparedPublicKey batch on valid-pk items
        for j in 0..CHUNK_SIZE {
            if batch_res[j] != ref_res[j] {
                divergences.fetch_add(1, Ordering::Relaxed);
            }
            if j % 16 == 0 {
                let s = verify_scalar_with_ctx(&pks[j], &ctxs[j], &msgs[j], &sigs[j]);
                if s != ref_res[j] {
                    divergences.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        // Also cross-check PreparedPublicKey batch on first 32 valid-pk items per chunk
        let mut preps = Vec::with_capacity(32);
        let mut prep_idx = Vec::with_capacity(32);
        for j in 0..CHUNK_SIZE {
            if let Some(ppk) = PreparedPublicKey::from_bytes(&pks[j]) {
                preps.push(ppk);
                prep_idx.push(j);
                if preps.len() == 32 {
                    break;
                }
            }
        }
        if !preps.is_empty() {
            let p_items: Vec<PreparedVerifyItem<'_>> = preps
                .iter()
                .zip(prep_idx.iter())
                .map(|(ppk, &j)| PreparedVerifyItem::with_context(ppk, &ctxs[j], &msgs[j], &sigs[j]))
                .collect();
            let mut p_res = vec![false; p_items.len()];
            verify_prepared_batch_into(&p_items, &mut p_res);
            for (k, &j) in prep_idx.iter().enumerate() {
                if p_res[k] != ref_res[j] {
                    divergences.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        valid_count.fetch_add(local_valid, Ordering::Relaxed);
        invalid_count.fetch_add(local_invalid, Ordering::Relaxed);
    });

    let dt = t0.elapsed().as_secs_f64();
    let v = valid_count.load(Ordering::Relaxed);
    let inv = invalid_count.load(Ordering::Relaxed);
    let div = divergences.load(Ordering::Relaxed);
    println!(
        "Completed {} differential cases in {:.2}s ({} valid, {} invalid, {} divergences)",
        v + inv,
        dt,
        v,
        inv,
        div
    );
    assert_eq!(v + inv, TOTAL_CASES);
    assert_eq!(div, 0, "Differential fuzzing found divergences!");
}
