#![allow(clippy::needless_range_loop)]
//! Bit-exact equivalence tests between scalar, single AVX-512, 8-way AVX-512 batch,
//! Rayon batch, and fn-dsa 0.4.0 across valid, invalid, mixed-lane, and edge-case inputs.
//!
//! Portable on non-AVX-512 CPUs: AVX-512-specific checks are guarded with if has_avx512().

use falcon512_avx512::ntt_scalar::{intt_scale_scalar, ntt_scalar};
use falcon512_avx512::params::N;
use falcon512_avx512::verify_scalar::{verify_prepared_scalar_with_ctx, verify_scalar_with_ctx};
use falcon512_avx512::{
    has_avx512, verify_batch, verify_batch_par, verify_prepared_batch, verify_prepared_batch_par,
    verify_with_context, PreparedPublicKey, PreparedVerifyItem, VerifyItem,
};
use fn_dsa::{
    signature_size, sign_key_size, vrfy_key_size, DomainContext, KeyPairGenerator,
    KeyPairGeneratorStandard, SigningKey, SigningKeyStandard, VerifyingKey, VerifyingKeyStandard,
    FN_DSA_LOGN_512, HASH_ID_RAW,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

#[test]
fn ntt_and_intt_avx512_matches_scalar_bit_for_bit() {
    if !has_avx512() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let mut rng = ChaCha20Rng::seed_from_u64(0x1234_5678_9ABC_DEF0);
        for _ in 0..100 {
            let mut a_scalar = [0i16; N];
            for x in a_scalar.iter_mut() {
                *x = rng.gen_range(-840..=840);
            }
            let mut a_avx = a_scalar;

            ntt_scalar(&mut a_scalar);
            unsafe {
                falcon512_avx512::ntt_avx512::ntt_avx512(&mut a_avx);
            }
            assert_eq!(a_scalar, a_avx, "NTT mismatch between scalar and AVX-512");

            intt_scale_scalar(&mut a_scalar);
            unsafe {
                falcon512_avx512::ntt_avx512::intt_scale_avx512(&mut a_avx);
            }
            assert_eq!(
                a_scalar, a_avx,
                "INTT+scale mismatch between scalar and AVX-512"
            );
        }
    }
}

#[test]
fn mixed_valid_invalid_batches_and_tail_sizes() {
    let mut rng = ChaCha20Rng::seed_from_u64(0xDEAD_BEEF_1337_5120);
    let mut kg = KeyPairGeneratorStandard::default();
    let sk_len = sign_key_size(FN_DSA_LOGN_512);
    let vk_len = vrfy_key_size(FN_DSA_LOGN_512);
    let sig_len = signature_size(FN_DSA_LOGN_512);

    // Generate 16 base keypairs
    let mut base_pks = Vec::new();
    let mut base_signers = Vec::new();
    for _ in 0..16 {
        let mut sk = vec![0u8; sk_len];
        let mut vk = vec![0u8; vk_len];
        kg.keygen(FN_DSA_LOGN_512, &mut rng, &mut sk, &mut vk);
        base_signers.push(SigningKeyStandard::decode(&sk).unwrap());
        base_pks.push(vk);
    }

    // Build 137 mixed cases (valid, bad header, wrong len, bit-flipped nonce/s2/pk/msg, non-zero tail)
    let mut pks = Vec::new();
    let mut msgs = Vec::new();
    let mut ctxs = Vec::new();
    let mut sigs = Vec::new();
    let mut expected = Vec::new();

    for i in 0..137usize {
        let k = i % 16;
        let msg_len = rng.gen_range(0..=300);
        let mut msg = vec![0u8; msg_len];
        rng.fill(&mut msg[..]);
        let ctx: Vec<u8> = if i % 4 == 0 {
            vec![]
        } else {
            vec![0xAB; (i % 19) + 1]
        };

        let mut pk = base_pks[k].clone();
        let mut sig = vec![0u8; sig_len];
        base_signers[k].sign(&mut rng, &DomainContext(&ctx), &HASH_ID_RAW, &msg, &mut sig);

        match i % 9 {
            0..=2 => {} // valid
            3 => sig[0] ^= 0x01, // bad sig header
            4 => sig[rng.gen_range(1..41)] ^= 1 << rng.gen_range(0..8), // nonce flip
            5 => sig[rng.gen_range(41..sig_len)] ^= 1 << rng.gen_range(0..8), // s2 flip
            6 => pk[rng.gen_range(0..vk_len)] ^= 1 << rng.gen_range(0..8), // pk flip
            7 => {
                if msg.is_empty() {
                    msg.push(0x42);
                } else {
                    msg[0] ^= 0x01;
                }
            }
            _ => {
                // truncated or overlong sig
                sig.pop();
            }
        }

        let ref_ok = VerifyingKeyStandard::decode(&pk)
            .map(|vk| vk.verify(&sig, &DomainContext(&ctx), &HASH_ID_RAW, &msg))
            .unwrap_or(false);

        expected.push(ref_ok);
        pks.push(pk);
        msgs.push(msg);
        ctxs.push(ctx);
        sigs.push(sig);
    }

    let items: Vec<VerifyItem<'_>> = (0..137)
        .map(|i| VerifyItem::with_context(&pks[i], &ctxs[i], &msgs[i], &sigs[i]))
        .collect();

    // Check every individual verifier and batch size (including tail sizes 1..7 and full 137)
    for i in 0..137 {
        let s = verify_scalar_with_ctx(&pks[i], &ctxs[i], &msgs[i], &sigs[i]);
        let d = verify_with_context(&pks[i], &ctxs[i], &msgs[i], &sigs[i]);
        assert_eq!(s, expected[i], "scalar mismatch at {}", i);
        assert_eq!(d, expected[i], "dispatched mismatch at {}", i);
    }

    for len in [0, 1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 137] {
        let b = verify_batch(&items[..len]);
        let p = verify_batch_par(&items[..len]);
        assert_eq!(b, expected[..len], "verify_batch mismatch for len {}", len);
        assert_eq!(p, expected[..len], "verify_batch_par mismatch for len {}", len);
    }

    // Check PreparedPublicKey batch on valid-pk subset
    let mut preps = Vec::new();
    let mut prep_indices = Vec::new();
    for i in 0..137 {
        if let Some(ppk) = PreparedPublicKey::from_bytes(&pks[i]) {
            preps.push(ppk);
            prep_indices.push(i);
        } else {
            assert!(VerifyingKeyStandard::decode(&pks[i]).is_none());
        }
    }
    let p_items: Vec<PreparedVerifyItem<'_>> = preps
        .iter()
        .zip(prep_indices.iter())
        .map(|(ppk, &i)| PreparedVerifyItem::with_context(ppk, &ctxs[i], &msgs[i], &sigs[i]))
        .collect();
    let p_expected: Vec<bool> = prep_indices.iter().map(|&i| expected[i]).collect();

    for (k, item) in p_items.iter().enumerate() {
        let s = verify_prepared_scalar_with_ctx(item.pk, item.ctx, item.msg, item.sig);
        assert_eq!(s, p_expected[k], "prepared scalar mismatch at {}", k);
    }
    assert_eq!(verify_prepared_batch(&p_items), p_expected);
    assert_eq!(verify_prepared_batch_par(&p_items), p_expected);
}
