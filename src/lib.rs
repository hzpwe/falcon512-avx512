//! # falcon512-avx512
//!
//! Pure-Rust 8-way AVX-512 batch **Falcon-512 / FN-DSA-512** signature verifier
//! engineered for post-quantum Solana validator sigverify pipelines.
//!
//! - 8-way AVX-512 SHAKE256 (vpternlogq + vprolq) for SHAKE256(pk), mu, and lockstep hash_to_point.
//! - 32-lane AVX-512 16-bit Montgomery NTT/INTT (avx512bw) keeping all 512 coefficients in 16 zmm registers.
//! - 100% bit-exact parity with Thomas Pornin's fn-dsa 0.4.0 reference implementation.
//! - Runtime CPU dispatch (avx512f + avx512bw) with portable bit-exact scalar fallback.
//! - Zero C FFI, zero external runtime crypto dependencies.

pub mod codec;
pub mod keccak_avx512;
pub mod keccak_scalar;
pub mod ntt_avx512;
pub mod ntt_scalar;
pub mod params;
pub mod verify_avx512;
pub mod verify_scalar;

use crate::codec::decode_pk;
use crate::keccak_scalar::shake256_hashed_pk;
use crate::params::{MU_BYTES, N};

/// Pre-decoded Falcon-512 / FN-DSA-512 verifying key.
/// Caches both the 512 centered NTT coefficients h and the 64-byte SHAKE256(pk) digest,
/// allowing validators with cached pubkeys to skip pubkey decoding and SHAKE256(pk).
#[derive(Clone, Debug)]
pub struct PreparedPublicKey {
    pub(crate) h: [i16; N],
    pub(crate) hashed_pk: [u8; MU_BYTES],
}

impl PreparedPublicKey {
    /// Decode and prepare an 897-byte FN-DSA-512 verifying key.
    /// Returns None if the key length, header byte (0x09), or any 14-bit coefficient is invalid.
    pub fn from_bytes(pk: &[u8]) -> Option<Self> {
        let mut h = [0i16; N];
        if !decode_pk(pk, &mut h) {
            return None;
        }
        let hashed_pk = shake256_hashed_pk(pk);
        Some(Self { h, hashed_pk })
    }
}

/// One verification request from raw wire bytes.
#[derive(Clone, Copy, Debug)]
pub struct VerifyItem<'a> {
    pub pk: &'a [u8],
    pub msg: &'a [u8],
    pub sig: &'a [u8],
    /// Domain separation context (up to 255 bytes; empty &[] = DOMAIN_NONE).
    pub ctx: &'a [u8],
}

impl<'a> VerifyItem<'a> {
    #[inline]
    pub const fn new(pk: &'a [u8], msg: &'a [u8], sig: &'a [u8]) -> Self {
        Self {
            pk,
            msg,
            sig,
            ctx: &[],
        }
    }

    #[inline]
    pub const fn with_context(pk: &'a [u8], ctx: &'a [u8], msg: &'a [u8], sig: &'a [u8]) -> Self {
        Self { pk, msg, sig, ctx }
    }
}

/// One verification request using a pre-decoded PreparedPublicKey.
#[derive(Clone, Copy, Debug)]
pub struct PreparedVerifyItem<'a> {
    pub pk: &'a PreparedPublicKey,
    pub msg: &'a [u8],
    pub sig: &'a [u8],
    /// Domain separation context (up to 255 bytes; empty &[] = DOMAIN_NONE).
    pub ctx: &'a [u8],
}

impl<'a> PreparedVerifyItem<'a> {
    #[inline]
    pub const fn new(pk: &'a PreparedPublicKey, msg: &'a [u8], sig: &'a [u8]) -> Self {
        Self {
            pk,
            msg,
            sig,
            ctx: &[],
        }
    }

    #[inline]
    pub const fn with_context(
        pk: &'a PreparedPublicKey,
        ctx: &'a [u8],
        msg: &'a [u8],
        sig: &'a [u8],
    ) -> Self {
        Self { pk, msg, sig, ctx }
    }
}

/// Returns true if this CPU supports both AVX-512F and AVX-512BW at runtime.
#[inline]
pub fn has_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Verify a single Falcon-512 / FN-DSA-512 signature from raw wire bytes (empty domain context).
#[inline]
pub fn verify(pk: &[u8], msg: &[u8], sig: &[u8]) -> bool {
    verify_with_context(pk, &[], msg, sig)
}

/// Verify a single Falcon-512 / FN-DSA-512 signature with an explicit domain separation context.
#[inline]
pub fn verify_with_context(pk: &[u8], ctx: &[u8], msg: &[u8], sig: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        return unsafe { verify_avx512::verify_single_avx512_with_ctx(pk, ctx, msg, sig) };
    }
    verify_scalar::verify_scalar_with_ctx(pk, ctx, msg, sig)
}

/// Verify a single signature using a pre-decoded PreparedPublicKey.
#[inline]
pub fn verify_prepared(pk: &PreparedPublicKey, msg: &[u8], sig: &[u8]) -> bool {
    verify_prepared_with_context(pk, &[], msg, sig)
}

/// Verify a single signature using a pre-decoded PreparedPublicKey and explicit domain context.
#[inline]
pub fn verify_prepared_with_context(
    pk: &PreparedPublicKey,
    ctx: &[u8],
    msg: &[u8],
    sig: &[u8],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        return unsafe { verify_avx512::verify_prepared_single_avx512_with_ctx(pk, ctx, msg, sig) };
    }
    verify_scalar::verify_prepared_scalar_with_ctx(pk, ctx, msg, sig)
}

/// Verify a single signature against an externally computed 64-byte message representative mu
/// (equivalent to fn-dsa's HASH_ID_EXTMU, used by official KAT vectors).
#[inline]
pub fn verify_extmu(pk: &[u8], mu: &[u8], sig: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        return unsafe { verify_avx512::verify_extmu_avx512(pk, mu, sig) };
    }
    verify_scalar::verify_extmu_scalar(pk, mu, sig)
}

/// Verify a batch of raw wire-byte signatures on a single thread using 8-way AVX-512
/// (or scalar fallback on non-AVX-512 CPUs).
pub fn verify_batch(items: &[VerifyItem<'_>]) -> Vec<bool> {
    let mut out = vec![false; items.len()];
    verify_batch_into(items, &mut out);
    out
}

/// Verify a batch of raw wire-byte signatures into a caller-provided output slice.
pub fn verify_batch_into(items: &[VerifyItem<'_>], out: &mut [bool]) {
    assert_eq!(items.len(), out.len(), "output slice length mismatch");
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        for (chunk, out_chunk) in items.chunks(8).zip(out.chunks_mut(8)) {
            unsafe {
                verify_avx512::verify_chunk8_avx512(chunk, out_chunk);
            }
        }
        return;
    }
    for (item, slot) in items.iter().zip(out.iter_mut()) {
        *slot = verify_scalar::verify_scalar_with_ctx(item.pk, item.ctx, item.msg, item.sig);
    }
}

/// Verify a batch of raw wire-byte signatures in parallel across CPU cores using Rayon + 8-way AVX-512.
#[cfg(feature = "rayon")]
pub fn verify_batch_par(items: &[VerifyItem<'_>]) -> Vec<bool> {
    let mut out = vec![false; items.len()];
    verify_batch_par_into(items, &mut out);
    out
}

/// Parallel batch verification into a caller-provided output slice.
#[cfg(feature = "rayon")]
pub fn verify_batch_par_into(items: &[VerifyItem<'_>], out: &mut [bool]) {
    use rayon::prelude::*;
    assert_eq!(items.len(), out.len(), "output slice length mismatch");
    #[cfg(target_arch = "x86_64")]
    let avx512 = has_avx512();
    #[cfg(not(target_arch = "x86_64"))]
    let avx512 = false;

    items
        .par_chunks(64)
        .zip(out.par_chunks_mut(64))
        .for_each(|(chunk, out_chunk)| {
            #[cfg(target_arch = "x86_64")]
            if avx512 {
                for (c8, o8) in chunk.chunks(8).zip(out_chunk.chunks_mut(8)) {
                    unsafe {
                        verify_avx512::verify_chunk8_avx512(c8, o8);
                    }
                }
                return;
            }
            let _ = avx512;
            for (item, slot) in chunk.iter().zip(out_chunk.iter_mut()) {
                *slot =
                    verify_scalar::verify_scalar_with_ctx(item.pk, item.ctx, item.msg, item.sig);
            }
        });
}

/// Verify a batch of items with pre-decoded PreparedPublicKeys on a single thread
/// using 8-way AVX-512 (or scalar fallback).
pub fn verify_prepared_batch(items: &[PreparedVerifyItem<'_>]) -> Vec<bool> {
    let mut out = vec![false; items.len()];
    verify_prepared_batch_into(items, &mut out);
    out
}

/// Verify a batch of prepared items into a caller-provided output slice.
pub fn verify_prepared_batch_into(items: &[PreparedVerifyItem<'_>], out: &mut [bool]) {
    assert_eq!(items.len(), out.len(), "output slice length mismatch");
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        for (chunk, out_chunk) in items.chunks(8).zip(out.chunks_mut(8)) {
            unsafe {
                verify_avx512::verify_prepared_chunk8_avx512(chunk, out_chunk);
            }
        }
        return;
    }
    for (item, slot) in items.iter().zip(out.iter_mut()) {
        *slot =
            verify_scalar::verify_prepared_scalar_with_ctx(item.pk, item.ctx, item.msg, item.sig);
    }
}

/// Verify a batch of prepared items in parallel across CPU cores using Rayon + 8-way AVX-512.
#[cfg(feature = "rayon")]
pub fn verify_prepared_batch_par(items: &[PreparedVerifyItem<'_>]) -> Vec<bool> {
    let mut out = vec![false; items.len()];
    verify_prepared_batch_par_into(items, &mut out);
    out
}

/// Parallel prepared batch verification into a caller-provided output slice.
#[cfg(feature = "rayon")]
pub fn verify_prepared_batch_par_into(items: &[PreparedVerifyItem<'_>], out: &mut [bool]) {
    use rayon::prelude::*;
    assert_eq!(items.len(), out.len(), "output slice length mismatch");
    #[cfg(target_arch = "x86_64")]
    let avx512 = has_avx512();
    #[cfg(not(target_arch = "x86_64"))]
    let avx512 = false;

    items
        .par_chunks(64)
        .zip(out.par_chunks_mut(64))
        .for_each(|(chunk, out_chunk)| {
            #[cfg(target_arch = "x86_64")]
            if avx512 {
                for (c8, o8) in chunk.chunks(8).zip(out_chunk.chunks_mut(8)) {
                    unsafe {
                        verify_avx512::verify_prepared_chunk8_avx512(c8, o8);
                    }
                }
                return;
            }
            let _ = avx512;
            for (item, slot) in chunk.iter().zip(out_chunk.iter_mut()) {
                *slot = verify_scalar::verify_prepared_scalar_with_ctx(
                    item.pk, item.ctx, item.msg, item.sig,
                );
            }
        });
}
