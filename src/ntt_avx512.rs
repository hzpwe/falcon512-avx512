#![allow(clippy::needless_range_loop)] // index loops kept deliberately in SIMD/NTT hot paths for codegen
//! 32-lane AVX-512 (avx512f + avx512bw) 16-bit signed Montgomery NTT, INTT,
//! pointwise multiplication, and vectorized L-infinity / L2 norm check for Falcon-512.
//!
//! All 512 coefficients live in 16 __m512i (zmm) registers for the entire verification pipeline.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::params::{
    BARRETT_V, B_INF, INTT_SCALE, INTT_SCALE_QINV, N, Q, QINV, SQBETA, ZETAS_FWD, ZETAS_FWD_QINV,
    ZETAS_INV, ZETAS_INV_QINV,
};

const fn make_intra_table(
    zetas: &[i16; 512],
    m: usize,
    ht: usize,
) -> [[i16; 32]; 16] {
    let mut out = [[0i16; 32]; 16];
    let step = ht * 2;
    let mut vec_idx = 0;
    while vec_idx < 16 {
        let base_coeff = vec_idx * 32;
        let mut lane = 0;
        while lane < 32 {
            let block_idx = (base_coeff + lane) / step;
            out[vec_idx][lane] = zetas[m + block_idx];
            lane += 1;
        }
        vec_idx += 1;
    }
    out
}

const FWD_Z_L4: [[i16; 32]; 16] = make_intra_table(&ZETAS_FWD, 16, 16);
const FWD_ZQ_L4: [[i16; 32]; 16] = make_intra_table(&ZETAS_FWD_QINV, 16, 16);
const FWD_Z_L5: [[i16; 32]; 16] = make_intra_table(&ZETAS_FWD, 32, 8);
const FWD_ZQ_L5: [[i16; 32]; 16] = make_intra_table(&ZETAS_FWD_QINV, 32, 8);
const FWD_Z_L6: [[i16; 32]; 16] = make_intra_table(&ZETAS_FWD, 64, 4);
const FWD_ZQ_L6: [[i16; 32]; 16] = make_intra_table(&ZETAS_FWD_QINV, 64, 4);
const FWD_Z_L7: [[i16; 32]; 16] = make_intra_table(&ZETAS_FWD, 128, 2);
const FWD_ZQ_L7: [[i16; 32]; 16] = make_intra_table(&ZETAS_FWD_QINV, 128, 2);
const FWD_Z_L8: [[i16; 32]; 16] = make_intra_table(&ZETAS_FWD, 256, 1);
const FWD_ZQ_L8: [[i16; 32]; 16] = make_intra_table(&ZETAS_FWD_QINV, 256, 1);

const INV_Z_L0: [[i16; 32]; 16] = make_intra_table(&ZETAS_INV, 256, 1);
const INV_ZQ_L0: [[i16; 32]; 16] = make_intra_table(&ZETAS_INV_QINV, 256, 1);
const INV_Z_L1: [[i16; 32]; 16] = make_intra_table(&ZETAS_INV, 128, 2);
const INV_ZQ_L1: [[i16; 32]; 16] = make_intra_table(&ZETAS_INV_QINV, 128, 2);
const INV_Z_L2: [[i16; 32]; 16] = make_intra_table(&ZETAS_INV, 64, 4);
const INV_ZQ_L2: [[i16; 32]; 16] = make_intra_table(&ZETAS_INV_QINV, 64, 4);
const INV_Z_L3: [[i16; 32]; 16] = make_intra_table(&ZETAS_INV, 32, 8);
const INV_ZQ_L3: [[i16; 32]; 16] = make_intra_table(&ZETAS_INV_QINV, 32, 8);
const INV_Z_L4: [[i16; 32]; 16] = make_intra_table(&ZETAS_INV, 16, 16);
const INV_ZQ_L4: [[i16; 32]; 16] = make_intra_table(&ZETAS_INV_QINV, 16, 16);

const fn make_perm_a(ht: usize) -> [i16; 32] {
    let mut p = [0i16; 32];
    let mut i = 0;
    while i < 32 {
        p[i] = (i & !ht) as i16;
        i += 1;
    }
    p
}

const fn make_perm_b(ht: usize) -> [i16; 32] {
    let mut p = [0i16; 32];
    let mut i = 0;
    while i < 32 {
        p[i] = (i | ht) as i16;
        i += 1;
    }
    p
}

const PERM_A_16: [i16; 32] = make_perm_a(16);
const PERM_B_16: [i16; 32] = make_perm_b(16);
const PERM_A_8: [i16; 32] = make_perm_a(8);
const PERM_B_8: [i16; 32] = make_perm_b(8);
const PERM_A_4: [i16; 32] = make_perm_a(4);
const PERM_B_4: [i16; 32] = make_perm_b(4);
const PERM_A_2: [i16; 32] = make_perm_a(2);
const PERM_B_2: [i16; 32] = make_perm_b(2);
const PERM_A_1: [i16; 32] = make_perm_a(1);
const PERM_B_1: [i16; 32] = make_perm_b(1);

const MASK_HI_16: u32 = 0xFFFF_0000;
const MASK_HI_8: u32 = 0xFF00_FF00;
const MASK_HI_4: u32 = 0xF0F0_F0F0;
const MASK_HI_2: u32 = 0xCCCC_CCCC;
const MASK_HI_1: u32 = 0xAAAA_AAAA;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn mont_mul_pre_512(a: __m512i, b: __m512i, b_qinv: __m512i, vq: __m512i) -> __m512i {
    let hi = _mm512_mulhi_epi16(a, b);
    let t = _mm512_mullo_epi16(a, b_qinv);
    let u = _mm512_mulhi_epi16(t, vq);
    _mm512_sub_epi16(hi, u)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn mont_mul_512(a: __m512i, b: __m512i, vq: __m512i, vqinv: __m512i) -> __m512i {
    let lo = _mm512_mullo_epi16(a, b);
    let hi = _mm512_mulhi_epi16(a, b);
    let t = _mm512_mullo_epi16(lo, vqinv);
    let u = _mm512_mulhi_epi16(t, vq);
    _mm512_sub_epi16(hi, u)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn barrett_reduce_512(a: __m512i, vq: __m512i, vv: __m512i, v512: __m512i) -> __m512i {
    let t = _mm512_mulhi_epi16(a, vv);
    let k = _mm512_srai_epi16::<10>(_mm512_add_epi16(t, v512));
    _mm512_sub_epi16(a, _mm512_mullo_epi16(k, vq))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn center_exact_512(a: __m512i, vq: __m512i, vv: __m512i, v512: __m512i) -> __m512i {
    let r = barrett_reduce_512(a, vq, vv, v512);
    let vpos = _mm512_set1_epi16(6144);
    let vneg = _mm512_set1_epi16(-6144);
    let m_hi = _mm512_cmpgt_epi16_mask(r, vpos);
    let r = _mm512_mask_sub_epi16(r, m_hi, r, vq);
    let m_lo = _mm512_cmplt_epi16_mask(r, vneg);
    _mm512_mask_add_epi16(r, m_lo, r, vq)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn ct_intra_layer(
    v: &mut [__m512i; 16],
    perm_a: &[i16; 32],
    perm_b: &[i16; 32],
    mask_hi: u32,
    z_tab: &[[i16; 32]; 16],
    zq_tab: &[[i16; 32]; 16],
    vq: __m512i,
) {
    let pa = _mm512_loadu_si512(perm_a.as_ptr() as *const __m512i);
    let pb = _mm512_loadu_si512(perm_b.as_ptr() as *const __m512i);
    for k in 0..16 {
        let x = v[k];
        let a = _mm512_permutexvar_epi16(pa, x);
        let b = _mm512_permutexvar_epi16(pb, x);
        let z = _mm512_loadu_si512(z_tab[k].as_ptr() as *const __m512i);
        let zq = _mm512_loadu_si512(zq_tab[k].as_ptr() as *const __m512i);
        let t = mont_mul_pre_512(b, z, zq, vq);
        let sum = _mm512_add_epi16(a, t);
        v[k] = _mm512_mask_sub_epi16(sum, mask_hi, a, t);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn gs_intra_layer(
    v: &mut [__m512i; 16],
    perm_a: &[i16; 32],
    perm_b: &[i16; 32],
    mask_hi: u32,
    z_tab: &[[i16; 32]; 16],
    zq_tab: &[[i16; 32]; 16],
    vq: __m512i,
) {
    let pa = _mm512_loadu_si512(perm_a.as_ptr() as *const __m512i);
    let pb = _mm512_loadu_si512(perm_b.as_ptr() as *const __m512i);
    for k in 0..16 {
        let x = v[k];
        let a = _mm512_permutexvar_epi16(pa, x);
        let b = _mm512_permutexvar_epi16(pb, x);
        let sum = _mm512_add_epi16(a, b);
        let diff = _mm512_sub_epi16(a, b);
        let z = _mm512_loadu_si512(z_tab[k].as_ptr() as *const __m512i);
        let zq = _mm512_loadu_si512(zq_tab[k].as_ptr() as *const __m512i);
        let prod = mont_mul_pre_512(diff, z, zq, vq);
        v[k] = _mm512_mask_blend_epi16(mask_hi, sum, prod);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn ntt_regs(v: &mut [__m512i; 16], vq: __m512i, vv: __m512i, v512: __m512i) {
    // Layer 0: m=1, ht=256 (8 vecs)
    {
        let z = _mm512_set1_epi16(ZETAS_FWD[1]);
        let zq = _mm512_set1_epi16(ZETAS_FWD_QINV[1]);
        for j in 0..8 {
            let x1 = v[j];
            let x2 = mont_mul_pre_512(v[j + 8], z, zq, vq);
            v[j] = _mm512_add_epi16(x1, x2);
            v[j + 8] = _mm512_sub_epi16(x1, x2);
        }
    }
    // Layer 1: m=2, ht=128 (4 vecs)
    for i in 0..2 {
        let z = _mm512_set1_epi16(ZETAS_FWD[2 + i]);
        let zq = _mm512_set1_epi16(ZETAS_FWD_QINV[2 + i]);
        let base = i * 8;
        for j in 0..4 {
            let x1 = v[base + j];
            let x2 = mont_mul_pre_512(v[base + j + 4], z, zq, vq);
            v[base + j] = _mm512_add_epi16(x1, x2);
            v[base + j + 4] = _mm512_sub_epi16(x1, x2);
        }
    }
    // Layer 2: m=4, ht=64 (2 vecs) + Barrett reduce
    for i in 0..4 {
        let z = _mm512_set1_epi16(ZETAS_FWD[4 + i]);
        let zq = _mm512_set1_epi16(ZETAS_FWD_QINV[4 + i]);
        let base = i * 4;
        for j in 0..2 {
            let x1 = v[base + j];
            let x2 = mont_mul_pre_512(v[base + j + 2], z, zq, vq);
            v[base + j] = barrett_reduce_512(_mm512_add_epi16(x1, x2), vq, vv, v512);
            v[base + j + 2] = barrett_reduce_512(_mm512_sub_epi16(x1, x2), vq, vv, v512);
        }
    }
    // Layer 3: m=8, ht=32 (1 vec)
    for i in 0..8 {
        let z = _mm512_set1_epi16(ZETAS_FWD[8 + i]);
        let zq = _mm512_set1_epi16(ZETAS_FWD_QINV[8 + i]);
        let base = i * 2;
        let x1 = v[base];
        let x2 = mont_mul_pre_512(v[base + 1], z, zq, vq);
        v[base] = _mm512_add_epi16(x1, x2);
        v[base + 1] = _mm512_sub_epi16(x1, x2);
    }
    // Layers 4..8: intra-vector butterflies (ht = 16, 8, 4, 2, 1)
    ct_intra_layer(v, &PERM_A_16, &PERM_B_16, MASK_HI_16, &FWD_Z_L4, &FWD_ZQ_L4, vq);
    ct_intra_layer(v, &PERM_A_8, &PERM_B_8, MASK_HI_8, &FWD_Z_L5, &FWD_ZQ_L5, vq);
    for k in 0..16 {
        v[k] = barrett_reduce_512(v[k], vq, vv, v512);
    }
    ct_intra_layer(v, &PERM_A_4, &PERM_B_4, MASK_HI_4, &FWD_Z_L6, &FWD_ZQ_L6, vq);
    ct_intra_layer(v, &PERM_A_2, &PERM_B_2, MASK_HI_2, &FWD_Z_L7, &FWD_ZQ_L7, vq);
    ct_intra_layer(v, &PERM_A_1, &PERM_B_1, MASK_HI_1, &FWD_Z_L8, &FWD_ZQ_L8, vq);
    for k in 0..16 {
        v[k] = barrett_reduce_512(v[k], vq, vv, v512);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn intt_scale_regs(v: &mut [__m512i; 16], vq: __m512i, vv: __m512i, v512: __m512i) {
    // Layers 0..4: intra-vector GS butterflies (t = 1, 2, 4, 8, 16)
    gs_intra_layer(v, &PERM_A_1, &PERM_B_1, MASK_HI_1, &INV_Z_L0, &INV_ZQ_L0, vq);
    gs_intra_layer(v, &PERM_A_2, &PERM_B_2, MASK_HI_2, &INV_Z_L1, &INV_ZQ_L1, vq);
    for k in 0..16 {
        v[k] = barrett_reduce_512(v[k], vq, vv, v512);
    }
    gs_intra_layer(v, &PERM_A_4, &PERM_B_4, MASK_HI_4, &INV_Z_L2, &INV_ZQ_L2, vq);
    gs_intra_layer(v, &PERM_A_8, &PERM_B_8, MASK_HI_8, &INV_Z_L3, &INV_ZQ_L3, vq);
    for k in 0..16 {
        v[k] = barrett_reduce_512(v[k], vq, vv, v512);
    }
    gs_intra_layer(v, &PERM_A_16, &PERM_B_16, MASK_HI_16, &INV_Z_L4, &INV_ZQ_L4, vq);

    // Layer 5: hm=8, t=32 (1 vec) + Barrett reduce
    for i in 0..8 {
        let z = _mm512_set1_epi16(ZETAS_INV[8 + i]);
        let zq = _mm512_set1_epi16(ZETAS_INV_QINV[8 + i]);
        let base = i * 2;
        let x1 = v[base];
        let x2 = v[base + 1];
        v[base] = barrett_reduce_512(_mm512_add_epi16(x1, x2), vq, vv, v512);
        v[base + 1] = barrett_reduce_512(
            mont_mul_pre_512(_mm512_sub_epi16(x1, x2), z, zq, vq),
            vq,
            vv,
            v512,
        );
    }
    // Layer 6: hm=4, t=64 (2 vecs)
    for i in 0..4 {
        let z = _mm512_set1_epi16(ZETAS_INV[4 + i]);
        let zq = _mm512_set1_epi16(ZETAS_INV_QINV[4 + i]);
        let base = i * 4;
        for j in 0..2 {
            let x1 = v[base + j];
            let x2 = v[base + j + 2];
            v[base + j] = _mm512_add_epi16(x1, x2);
            v[base + j + 2] = mont_mul_pre_512(_mm512_sub_epi16(x1, x2), z, zq, vq);
        }
    }
    // Layer 7: hm=2, t=128 (4 vecs) + Barrett reduce
    for i in 0..2 {
        let z = _mm512_set1_epi16(ZETAS_INV[2 + i]);
        let zq = _mm512_set1_epi16(ZETAS_INV_QINV[2 + i]);
        let base = i * 8;
        for j in 0..4 {
            let x1 = v[base + j];
            let x2 = v[base + j + 4];
            v[base + j] = barrett_reduce_512(_mm512_add_epi16(x1, x2), vq, vv, v512);
            v[base + j + 4] = barrett_reduce_512(
                mont_mul_pre_512(_mm512_sub_epi16(x1, x2), z, zq, vq),
                vq,
                vv,
                v512,
            );
        }
    }
    // Layer 8: hm=1, t=256 (8 vecs) + final scale by INTT_SCALE
    let z = _mm512_set1_epi16(ZETAS_INV[1]);
    let zq = _mm512_set1_epi16(ZETAS_INV_QINV[1]);
    let vf = _mm512_set1_epi16(INTT_SCALE);
    let vfq = _mm512_set1_epi16(INTT_SCALE_QINV);
    for j in 0..8 {
        let x1 = v[j];
        let x2 = v[j + 8];
        let y1 = _mm512_add_epi16(x1, x2);
        let y2 = mont_mul_pre_512(_mm512_sub_epi16(x1, x2), z, zq, vq);
        v[j] = mont_mul_pre_512(y1, vf, vfq, vq);
        v[j + 8] = mont_mul_pre_512(y2, vf, vfq, vq);
    }
}

/// Complete AVX-512 polynomial verification step:
/// Computes s1 = center(c - INTT(NTT(s2) * h) mod q), checks |s1[i]| <= 840,
/// and checks ||s1||^2 + ||s2||^2 <= SQBETA (34034726) entirely in zmm registers.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn verify_poly_avx512(s2: &[i16; N], h: &[i16; N], c: &[u16; N]) -> bool {
    let vq = _mm512_set1_epi16(Q);
    let vqinv = _mm512_set1_epi16(QINV);
    let vv = _mm512_set1_epi16(BARRETT_V);
    let v512 = _mm512_set1_epi16(512);
    let vbinf = _mm512_set1_epi16(B_INF);

    let mut v = [_mm512_setzero_si512(); 16];
    let mut norm_acc = _mm512_setzero_si512();

    for k in 0..16 {
        let s2_k = _mm512_loadu_si512(s2.as_ptr().add(k * 32) as *const __m512i);
        v[k] = s2_k;
        norm_acc = _mm512_add_epi32(norm_acc, _mm512_madd_epi16(s2_k, s2_k));
    }

    ntt_regs(&mut v, vq, vv, v512);

    for k in 0..16 {
        let h_k = _mm512_loadu_si512(h.as_ptr().add(k * 32) as *const __m512i);
        v[k] = mont_mul_512(v[k], h_k, vq, vqinv);
    }

    intt_scale_regs(&mut v, vq, vv, v512);

    let mut linf_bad: u32 = 0;
    for k in 0..16 {
        let c_k = _mm512_loadu_si512(c.as_ptr().add(k * 32) as *const __m512i);
        let diff = _mm512_sub_epi16(c_k, v[k]);
        let s1_k = center_exact_512(diff, vq, vv, v512);
        let abs_s1 = _mm512_abs_epi16(s1_k);
        linf_bad |= _mm512_cmpgt_epi16_mask(abs_s1, vbinf);
        norm_acc = _mm512_add_epi32(norm_acc, _mm512_madd_epi16(s1_k, s1_k));
    }

    if linf_bad != 0 {
        return false;
    }

    let total_sq = _mm512_reduce_add_epi32(norm_acc) as u32;
    total_sq <= SQBETA
}

/// Public helper for direct unit tests comparing AVX-512 NTT vs scalar NTT.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn ntt_avx512(a: &mut [i16; N]) {
    let vq = _mm512_set1_epi16(Q);
    let vv = _mm512_set1_epi16(BARRETT_V);
    let v512 = _mm512_set1_epi16(512);
    let mut v = [_mm512_setzero_si512(); 16];
    for k in 0..16 {
        v[k] = _mm512_loadu_si512(a.as_ptr().add(k * 32) as *const __m512i);
    }
    ntt_regs(&mut v, vq, vv, v512);
    for k in 0..16 {
        _mm512_storeu_si512(a.as_mut_ptr().add(k * 32) as *mut __m512i, v[k]);
    }
}

/// Public helper for direct unit tests comparing AVX-512 INTT+scale vs scalar INTT+scale.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn intt_scale_avx512(a: &mut [i16; N]) {
    let vq = _mm512_set1_epi16(Q);
    let vv = _mm512_set1_epi16(BARRETT_V);
    let v512 = _mm512_set1_epi16(512);
    let mut v = [_mm512_setzero_si512(); 16];
    for k in 0..16 {
        v[k] = _mm512_loadu_si512(a.as_ptr().add(k * 32) as *const __m512i);
    }
    intt_scale_regs(&mut v, vq, vv, v512);
    for k in 0..16 {
        _mm512_storeu_si512(a.as_mut_ptr().add(k * 32) as *mut __m512i, v[k]);
    }
}
