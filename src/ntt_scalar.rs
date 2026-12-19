//! Scalar 16-bit signed Montgomery NTT, pointwise multiplication, INTT, and norm check.
//! Matches fn-dsa's polynomial arithmetic modulo X^512 + 1 and q = 12289 bit-for-bit.

use crate::params::{
    BARRETT_V, B_INF, INTT_SCALE, INTT_SCALE_QINV, N, Q, QINV, SQBETA, ZETAS_FWD, ZETAS_FWD_QINV,
    ZETAS_INV, ZETAS_INV_QINV,
};

/// Signed 16-bit Montgomery multiplication: computes a * b * 2^{-16} mod q.
/// Using precomputed b_qinv = b.wrapping_mul(QINV).
#[inline(always)]
pub fn mont_mul_pre(a: i16, b: i16, b_qinv: i16) -> i16 {
    let hi = (((a as i32) * (b as i32)) >> 16) as i16;
    let t = a.wrapping_mul(b_qinv);
    let u = (((t as i32) * (Q as i32)) >> 16) as i16;
    hi.wrapping_sub(u)
}

/// Signed 16-bit Montgomery multiplication without precomputed b_qinv.
#[inline(always)]
pub fn mont_mul(a: i16, b: i16) -> i16 {
    let prod = (a as i32) * (b as i32);
    let lo = prod as i16;
    let hi = (prod >> 16) as i16;
    let t = lo.wrapping_mul(QINV);
    let u = (((t as i32) * (Q as i32)) >> 16) as i16;
    hi.wrapping_sub(u)
}

/// Barrett reduction for signed 16-bit integer a in [-32768, 32767] into [-6145, 6145].
#[inline(always)]
pub fn barrett_reduce(a: i16) -> i16 {
    let t = (((a as i32) * (BARRETT_V as i32)) >> 16) as i16;
    let k = (t.wrapping_add(512)) >> 10;
    a.wrapping_sub(k.wrapping_mul(Q))
}

/// Exact centering into [-6144, 6144] from any i16 in [-32768, 32767].
#[inline(always)]
pub fn center_exact(a: i16) -> i16 {
    let mut r = barrett_reduce(a);
    if r > 6144 {
        r -= Q;
    } else if r < -6144 {
        r += Q;
    }
    r
}

/// Forward Cooley-Tukey NTT over Z_12289[X] / (X^512 + 1) in-place.
/// Input: centered coefficients (e.g. s2 in [-840, 840]).
/// Output: NTT coefficients (reduced so |a[i]| < q).
pub fn ntt_scalar(a: &mut [i16; N]) {
    let mut t = N;
    for lm in 0..9 {
        let m = 1usize << lm;
        let ht = t >> 1;
        let mut j0 = 0usize;
        for i in 0..m {
            let z = ZETAS_FWD[m + i];
            let zq = ZETAS_FWD_QINV[m + i];
            for j in 0..ht {
                let j1 = j0 + j;
                let j2 = j1 + ht;
                let x1 = a[j1];
                let x2 = mont_mul_pre(a[j2], z, zq);
                a[j1] = x1.wrapping_add(x2);
                a[j2] = x1.wrapping_sub(x2);
            }
            j0 += t;
        }
        // Keep coefficients bounded well within i16 range:
        // Input |s2| <= 840; each layer adds up to ~7300, so reduce at lm = 2, 5, 8.
        if lm == 2 || lm == 5 || lm == 8 {
            for x in a.iter_mut() {
                *x = barrett_reduce(*x);
            }
        }
        t = ht;
    }
}

/// Pointwise Montgomery multiplication: a[i] = mont_mul(a[i], h[i]).
/// Produces a * h * 2^{-16} mod q.
#[inline]
pub fn pointwise_mul_scalar(a: &mut [i16; N], h: &[i16; N]) {
    for i in 0..N {
        a[i] = mont_mul(a[i], h[i]);
    }
}

/// Inverse Gentleman-Sande NTT + final scaling by 512^{-1} * 2^{32} mod q.
/// Undoes both the N=512 factor and the 2^{-16} factor from pointwise_mul.
pub fn intt_scale_scalar(a: &mut [i16; N]) {
    let mut t = 1usize;
    for lm in 0..9 {
        let hm = 1usize << (8 - lm);
        let dt = t << 1;
        let mut j0 = 0usize;
        for i in 0..hm {
            let z = ZETAS_INV[hm + i];
            let zq = ZETAS_INV_QINV[hm + i];
            for j in 0..t {
                let j1 = j0 + j;
                let j2 = j1 + t;
                let x1 = a[j1];
                let x2 = a[j2];
                a[j1] = x1.wrapping_add(x2);
                a[j2] = mont_mul_pre(x1.wrapping_sub(x2), z, zq);
            }
            j0 += dt;
        }
        // Reduce every 2 layers so sums never overflow i16
        if lm == 1 || lm == 3 || lm == 5 || lm == 7 {
            for x in a.iter_mut() {
                *x = barrett_reduce(*x);
            }
        }
        t = dt;
    }
    // Final scaling by 512^{-1} * 2^{32} mod q via Montgomery multiplication
    for x in a.iter_mut() {
        *x = mont_mul_pre(*x, INTT_SCALE, INTT_SCALE_QINV);
    }
}

/// Compute s1 = center(c - s2h mod q), verify |s1[i]| <= B_INF (840),
/// and verify ||s1||^2 + ||s2||^2 <= SQBETA (34034726).
#[inline]
pub fn check_s1_and_norm_scalar(c: &[u16; N], s2h: &[i16; N], s2: &[i16; N]) -> bool {
    let mut norm_sq: u32 = 0;
    for i in 0..N {
        let ci = c[i] as i16;
        // s2h[i] is in ~[-7300, 7300], ci in [0, 12288], so ci - s2h[i] is in [-7300, 19588] < 32767.
        let s1 = center_exact(ci.wrapping_sub(s2h[i]));
        if !(-B_INF..=B_INF).contains(&s1) {
            return false;
        }
        let s1_32 = s1 as i32;
        let s2_32 = s2[i] as i32;
        norm_sq += (s1_32 * s1_32 + s2_32 * s2_32) as u32;
    }
    norm_sq <= SQBETA
}
