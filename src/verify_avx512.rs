//! Single-signature AVX-512 and 8-way AVX-512 batch Falcon-512 / FN-DSA-512 verifiers.

#[cfg(target_arch = "x86_64")]
use crate::codec::{decode_pk, decode_sig_s2};
#[cfg(target_arch = "x86_64")]
use crate::keccak_avx512::{hash_to_point_8x, shake256_8x_mu, shake256_8x_pk};
#[cfg(target_arch = "x86_64")]
use crate::keccak_scalar::{hash_to_point_scalar, shake256_hashed_pk, shake256_mu};
#[cfg(target_arch = "x86_64")]
use crate::ntt_avx512::verify_poly_avx512;
#[cfg(target_arch = "x86_64")]
use crate::params::{MU_BYTES, N, NONCE_BYTES};
#[cfg(target_arch = "x86_64")]
use crate::{PreparedPublicKey, PreparedVerifyItem, VerifyItem};

///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn verify_single_avx512_with_ctx(
    pk: &[u8],
    ctx: &[u8],
    msg: &[u8],
    sig: &[u8],
) -> bool {
    if ctx.len() > 255 {
        return false;
    }
    let mut h = [0i16; N];
    if !decode_pk(pk, &mut h) {
        return false;
    }
    let mut s2 = [0i16; N];
    if !decode_sig_s2(sig, &mut s2) {
        return false;
    }
    let hashed_pk = shake256_hashed_pk(pk);
    let mu = shake256_mu(&hashed_pk, ctx, msg);
    let nonce: &[u8; NONCE_BYTES] = sig[1..41].try_into().unwrap();
    let mut c = [0u16; N];
    hash_to_point_scalar(nonce, &mu, &mut c);
    verify_poly_avx512(&s2, &h, &c)
}

///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn verify_prepared_single_avx512_with_ctx(
    pk: &PreparedPublicKey,
    ctx: &[u8],
    msg: &[u8],
    sig: &[u8],
) -> bool {
    if ctx.len() > 255 {
        return false;
    }
    let mut s2 = [0i16; N];
    if !decode_sig_s2(sig, &mut s2) {
        return false;
    }
    let mu = shake256_mu(&pk.hashed_pk, ctx, msg);
    let nonce: &[u8; NONCE_BYTES] = sig[1..41].try_into().unwrap();
    let mut c = [0u16; N];
    hash_to_point_scalar(nonce, &mu, &mut c);
    verify_poly_avx512(&s2, &pk.h, &c)
}

///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn verify_extmu_avx512(pk: &[u8], mu: &[u8], sig: &[u8]) -> bool {
    if mu.len() != MU_BYTES {
        return false;
    }
    let mut h = [0i16; N];
    if !decode_pk(pk, &mut h) {
        return false;
    }
    let mut s2 = [0i16; N];
    if !decode_sig_s2(sig, &mut s2) {
        return false;
    }
    let nonce: &[u8; NONCE_BYTES] = sig[1..41].try_into().unwrap();
    let mu_arr: &[u8; MU_BYTES] = mu.try_into().unwrap();
    let mut c = [0u16; N];
    hash_to_point_scalar(nonce, mu_arr, &mut c);
    verify_poly_avx512(&s2, &h, &c)
}

///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn verify_chunk8_avx512(items: &[VerifyItem<'_>], out: &mut [bool]) {
    let count = items.len();
    debug_assert!(count <= 8 && out.len() == count);

    let mut active = [false; 8];
    let mut hs = [[0i16; N]; 8];
    let mut s2s = [[0i16; N]; 8];
    let mut nonces = [[0u8; NONCE_BYTES]; 8];
    let mut pks: [&[u8]; 8] = [&[]; 8];
    let mut ctxs: [&[u8]; 8] = [&[]; 8];
    let mut msgs: [&[u8]; 8] = [&[]; 8];

    let mut any_valid = false;
    for i in 0..count {
        let item = &items[i];
        if item.ctx.len() <= 255
            && decode_pk(item.pk, &mut hs[i])
            && decode_sig_s2(item.sig, &mut s2s[i])
        {
            active[i] = true;
            any_valid = true;
            nonces[i].copy_from_slice(&item.sig[1..41]);
            pks[i] = item.pk;
            ctxs[i] = item.ctx;
            msgs[i] = item.msg;
        } else {
            out[i] = false;
        }
    }

    if !any_valid {
        return;
    }

    let mut hashed_pks = [[0u8; MU_BYTES]; 8];
    shake256_8x_pk(pks, active, &mut hashed_pks);

    let mut mus = [[0u8; MU_BYTES]; 8];
    shake256_8x_mu(&hashed_pks, ctxs, msgs, active, &mut mus);

    let mut cs = [[0u16; N]; 8];
    hash_to_point_8x(&nonces, &mus, active, &mut cs);

    for i in 0..count {
        if active[i] {
            out[i] = verify_poly_avx512(&s2s[i], &hs[i], &cs[i]);
        }
    }
}

///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn verify_prepared_chunk8_avx512(items: &[PreparedVerifyItem<'_>], out: &mut [bool]) {
    let count = items.len();
    debug_assert!(count <= 8 && out.len() == count);

    let mut active = [false; 8];
    let mut s2s = [[0i16; N]; 8];
    let mut nonces = [[0u8; NONCE_BYTES]; 8];
    let mut hashed_pks = [[0u8; MU_BYTES]; 8];
    let mut ctxs: [&[u8]; 8] = [&[]; 8];
    let mut msgs: [&[u8]; 8] = [&[]; 8];

    let mut any_valid = false;
    for i in 0..count {
        let item = &items[i];
        if item.ctx.len() <= 255 && decode_sig_s2(item.sig, &mut s2s[i]) {
            active[i] = true;
            any_valid = true;
            nonces[i].copy_from_slice(&item.sig[1..41]);
            hashed_pks[i] = item.pk.hashed_pk;
            ctxs[i] = item.ctx;
            msgs[i] = item.msg;
        } else {
            out[i] = false;
        }
    }

    if !any_valid {
        return;
    }

    let mut mus = [[0u8; MU_BYTES]; 8];
    shake256_8x_mu(&hashed_pks, ctxs, msgs, active, &mut mus);

    let mut cs = [[0u16; N]; 8];
    hash_to_point_8x(&nonces, &mus, active, &mut cs);

    for i in 0..count {
        if active[i] {
            out[i] = verify_poly_avx512(&s2s[i], &items[i].pk.h, &cs[i]);
        }
    }
}
