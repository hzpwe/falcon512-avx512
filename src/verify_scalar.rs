//! Portable bit-exact scalar Falcon-512 / FN-DSA-512 verifier (fallback for non-AVX-512 CPUs).

use crate::codec::{decode_pk, decode_sig_s2};
use crate::keccak_scalar::{hash_to_point_scalar, shake256_hashed_pk, shake256_mu};
use crate::ntt_scalar::{
    check_s1_and_norm_scalar, intt_scale_scalar, ntt_scalar, pointwise_mul_scalar,
};
use crate::params::{MU_BYTES, N, NONCE_BYTES};
use crate::PreparedPublicKey;

/// Verify a single Falcon-512 / FN-DSA-512 signature from raw bytes using pure scalar code.
pub fn verify_scalar_with_ctx(pk: &[u8], ctx: &[u8], msg: &[u8], sig: &[u8]) -> bool {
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
    verify_scalar_core(&h, &s2, nonce, &mu)
}

/// Verify a single signature using a pre-decoded PreparedPublicKey (scalar).
pub fn verify_prepared_scalar_with_ctx(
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
    verify_scalar_core(&pk.h, &s2, nonce, &mu)
}

/// Verify a single signature with an externally supplied 64-byte mu (HASH_ID_EXTMU).
pub fn verify_extmu_scalar(pk: &[u8], mu: &[u8], sig: &[u8]) -> bool {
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
    verify_scalar_core(&h, &s2, nonce, mu_arr)
}

#[inline]
fn verify_scalar_core(
    h: &[i16; N],
    s2: &[i16; N],
    nonce: &[u8; NONCE_BYTES],
    mu: &[u8; MU_BYTES],
) -> bool {
    let mut c = [0u16; N];
    hash_to_point_scalar(nonce, mu, &mut c);
    let mut t = *s2;
    ntt_scalar(&mut t);
    pointwise_mul_scalar(&mut t, h);
    intt_scale_scalar(&mut t);
    check_s1_and_norm_scalar(&c, &t, s2)
}
