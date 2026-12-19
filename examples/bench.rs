#![allow(clippy::needless_range_loop)]
//! Honest benchmarks comparing falcon512-avx512 against Thomas Pornin's fn-dsa 0.4.0
//! (both raw wire bytes and pre-decoded public keys, 1-core and 8-core).
//!
//! Run with:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench

use std::time::Instant;

use falcon512_avx512::verify_scalar::verify_scalar_with_ctx;
use falcon512_avx512::{
    has_avx512, verify, verify_batch, verify_batch_par, verify_prepared_batch,
    verify_prepared_batch_par, PreparedPublicKey, PreparedVerifyItem, VerifyItem,
};
use fn_dsa::{
    signature_size, sign_key_size, vrfy_key_size, KeyPairGenerator, KeyPairGeneratorStandard,
    SigningKey, SigningKeyStandard, VerifyingKey, VerifyingKey512, DOMAIN_NONE, FN_DSA_LOGN_512,
    HASH_ID_RAW,
};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

const BATCH: usize = 4096;
const MSG_LEN: usize = 256;
const NUM_KEYS: usize = 64;
const ITERS: usize = 5;

fn fmt_rate(total_sigs: usize, secs: f64) -> String {
    let rate = (total_sigs as f64) / secs;
    let us = (secs * 1e6) / (total_sigs as f64);
    format!("{:>10.0} sigs/s  ({:>6.3} us/sig)", rate, us)
}

fn bench<F: FnMut()>(name: &str, mut f: F) -> f64 {
    // Warmup
    f();
    let mut best = f64::INFINITY;
    for _ in 0..ITERS {
        let t0 = Instant::now();
        f();
        let dt = t0.elapsed().as_secs_f64();
        if dt < best {
            best = dt;
        }
    }
    println!("{:<46} {}", name, fmt_rate(BATCH, best));
    (BATCH as f64) / best
}

fn main() {
    println!("=== falcon512-avx512 Benchmark ===");
    println!(
        "Batch: {} sigs | Msg: {}B | AVX-512F+BW: {} | Rayon threads: {}",
        BATCH,
        MSG_LEN,
        has_avx512(),
        rayon::current_num_threads()
    );

    let mut rng = ChaCha20Rng::seed_from_u64(0xB30C_5120_1228_9001);
    let mut kg = KeyPairGeneratorStandard::default();
    let sk_len = sign_key_size(FN_DSA_LOGN_512);
    let vk_len = vrfy_key_size(FN_DSA_LOGN_512);
    let sig_len = signature_size(FN_DSA_LOGN_512);

    let mut base_pks = Vec::with_capacity(NUM_KEYS);
    let mut base_signers = Vec::with_capacity(NUM_KEYS);
    for _ in 0..NUM_KEYS {
        let mut sk = vec![0u8; sk_len];
        let mut vk = vec![0u8; vk_len];
        kg.keygen(FN_DSA_LOGN_512, &mut rng, &mut sk, &mut vk);
        base_signers.push(SigningKeyStandard::decode(&sk).unwrap());
        base_pks.push(vk);
    }

    let mut pks: Vec<Vec<u8>> = Vec::with_capacity(BATCH);
    let mut msgs: Vec<Vec<u8>> = Vec::with_capacity(BATCH);
    let mut sigs: Vec<Vec<u8>> = Vec::with_capacity(BATCH);

    for i in 0..BATCH {
        let k = i % NUM_KEYS;
        let mut msg = vec![0u8; MSG_LEN];
        rng.fill_bytes(&mut msg);
        let mut sig = vec![0u8; sig_len];
        base_signers[k].sign(&mut rng, &DOMAIN_NONE, &HASH_ID_RAW, &msg, &mut sig);
        pks.push(base_pks[k].clone());
        msgs.push(msg);
        sigs.push(sig);
    }

    let fn_dsa_pre: Vec<VerifyingKey512> = pks
        .iter()
        .map(|pk| VerifyingKey512::decode(pk).unwrap())
        .collect();
    let prep_pks: Vec<PreparedPublicKey> = pks
        .iter()
        .map(|pk| PreparedPublicKey::from_bytes(pk).unwrap())
        .collect();

    let items: Vec<VerifyItem<'_>> = (0..BATCH)
        .map(|i| VerifyItem::new(&pks[i], &msgs[i], &sigs[i]))
        .collect();
    let p_items: Vec<PreparedVerifyItem<'_>> = (0..BATCH)
        .map(|i| PreparedVerifyItem::new(&prep_pks[i], &msgs[i], &sigs[i]))
        .collect();

    println!("
--- Single-Core (1 thread) ---");
    let r_fndsa_raw_1 = bench("fn-dsa 0.4.0 (raw wire bytes)", || {
        let mut ok = true;
        for i in 0..BATCH {
            let vk = VerifyingKey512::decode(&pks[i]).unwrap();
            ok &= vk.verify(&sigs[i], &DOMAIN_NONE, &HASH_ID_RAW, &msgs[i]);
        }
        assert!(ok);
    });

    let r_fndsa_pre_1 = bench("fn-dsa 0.4.0 (pre-decoded VerifyingKey512)", || {
        let mut ok = true;
        for i in 0..BATCH {
            ok &= fn_dsa_pre[i].verify(&sigs[i], &DOMAIN_NONE, &HASH_ID_RAW, &msgs[i]);
        }
        assert!(ok);
    });

    let _r_scalar_1 = bench("falcon512-avx512 scalar (raw)", || {
        let mut ok = true;
        for i in 0..BATCH {
            ok &= verify_scalar_with_ctx(&pks[i], &[], &msgs[i], &sigs[i]);
        }
        assert!(ok);
    });

    let _r_single_1 = bench("falcon512-avx512 single AVX-512 (raw)", || {
        let mut ok = true;
        for i in 0..BATCH {
            ok &= verify(&pks[i], &msgs[i], &sigs[i]);
        }
        assert!(ok);
    });

    let r_batch_raw_1 = bench("falcon512-avx512 8x-batch AVX-512 (raw)", || {
        let res = verify_batch(&items);
        assert!(res.iter().all(|&x| x));
    });

    let r_batch_pre_1 = bench("falcon512-avx512 8x-batch AVX-512 (prepared)", || {
        let res = verify_prepared_batch(&p_items);
        assert!(res.iter().all(|&x| x));
    });

    println!("
--- Multi-Core ({} threads, Rayon) ---", rayon::current_num_threads());
    let r_fndsa_raw_par = bench("fn-dsa 0.4.0 + Rayon (raw wire bytes)", || {
        let res: Vec<bool> = (0..BATCH)
            .into_par_iter()
            .map(|i| {
                let vk = VerifyingKey512::decode(&pks[i]).unwrap();
                vk.verify(&sigs[i], &DOMAIN_NONE, &HASH_ID_RAW, &msgs[i])
            })
            .collect();
        assert!(res.iter().all(|&x| x));
    });

    let r_fndsa_pre_par = bench("fn-dsa 0.4.0 + Rayon (pre-decoded)", || {
        let res: Vec<bool> = (0..BATCH)
            .into_par_iter()
            .map(|i| fn_dsa_pre[i].verify(&sigs[i], &DOMAIN_NONE, &HASH_ID_RAW, &msgs[i]))
            .collect();
        assert!(res.iter().all(|&x| x));
    });

    let r_batch_raw_par = bench("falcon512-avx512 8x-batch + Rayon (raw)", || {
        let res = verify_batch_par(&items);
        assert!(res.iter().all(|&x| x));
    });

    let r_batch_pre_par = bench("falcon512-avx512 8x-batch + Rayon (prepared)", || {
        let res = verify_prepared_batch_par(&p_items);
        assert!(res.iter().all(|&x| x));
    });

    println!("
--- Speedups ---");
    println!(
        "1-core raw  vs fn-dsa raw:      {:.2}x",
        r_batch_raw_1 / r_fndsa_raw_1
    );
    println!(
        "1-core raw  vs fn-dsa pre:      {:.2}x",
        r_batch_raw_1 / r_fndsa_pre_1
    );
    println!(
        "1-core prep vs fn-dsa pre:      {:.2}x",
        r_batch_pre_1 / r_fndsa_pre_1
    );
    println!(
        "8-core raw  vs fn-dsa raw:      {:.2}x",
        r_batch_raw_par / r_fndsa_raw_par
    );
    println!(
        "8-core raw  vs fn-dsa pre:      {:.2}x",
        r_batch_raw_par / r_fndsa_pre_par
    );
    println!(
        "8-core prep vs fn-dsa pre:      {:.2}x",
        r_batch_pre_par / r_fndsa_pre_par
    );
}
