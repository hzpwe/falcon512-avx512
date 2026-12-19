#![allow(clippy::needless_range_loop)] // index loops kept deliberately in SIMD/NTT hot paths for codegen
//! 8-way AVX-512 Keccak-f[1600], SHAKE128x8, and SHAKE256x8 using vpternlogq & vprolq.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::keccak_scalar::{KECCAK_RC, SHAKE256_RATE};
use crate::params::{MU_BYTES, N, NONCE_BYTES, PK_BYTES};

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn xor3(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
    _mm512_ternarylogic_epi64::<0x96>(a, b, c)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn chi(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
    _mm512_ternarylogic_epi64::<0xD2>(a, b, c)
}

/// 8-way parallel Keccak-f[1600] over 25 __m512i lanes (8 independent 1600-bit states).
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn keccak_f1600_8x(st: &mut [__m512i; 25]) {
    let mut aba = st[0];  let mut abe = st[1];  let mut abi = st[2];  let mut abo = st[3];  let mut abu = st[4];
    let mut aga = st[5];  let mut age = st[6];  let mut agi = st[7];  let mut ago = st[8];  let mut agu = st[9];
    let mut aka = st[10]; let mut ake = st[11]; let mut aki = st[12]; let mut ako = st[13]; let mut aku = st[14];
    let mut ama = st[15]; let mut ame = st[16]; let mut ami = st[17]; let mut amo = st[18]; let mut amu = st[19];
    let mut asa = st[20]; let mut ase = st[21]; let mut asi = st[22]; let mut aso = st[23]; let mut asu = st[24];

    for round in (0..24).step_by(2) {
        // Round 0
        let bca = xor3(xor3(aba, aga, aka), ama, asa);
        let bce = xor3(xor3(abe, age, ake), ame, ase);
        let bci = xor3(xor3(abi, agi, aki), ami, asi);
        let bco = xor3(xor3(abo, ago, ako), amo, aso);
        let bcu = xor3(xor3(abu, agu, aku), amu, asu);

        let da = _mm512_xor_si512(bcu, _mm512_rol_epi64::<1>(bce));
        let de = _mm512_xor_si512(bca, _mm512_rol_epi64::<1>(bci));
        let di = _mm512_xor_si512(bce, _mm512_rol_epi64::<1>(bco));
        let do_ = _mm512_xor_si512(bci, _mm512_rol_epi64::<1>(bcu));
        let du = _mm512_xor_si512(bco, _mm512_rol_epi64::<1>(bca));

        let bca = _mm512_xor_si512(aba, da);
        let bce = _mm512_rol_epi64::<44>(_mm512_xor_si512(age, de));
        let bci = _mm512_rol_epi64::<43>(_mm512_xor_si512(aki, di));
        let bco = _mm512_rol_epi64::<21>(_mm512_xor_si512(amo, do_));
        let bcu = _mm512_rol_epi64::<14>(_mm512_xor_si512(asu, du));
        let eba = _mm512_xor_si512(chi(bca, bce, bci), _mm512_set1_epi64(KECCAK_RC[round] as i64));
        let ebe = chi(bce, bci, bco);
        let ebi = chi(bci, bco, bcu);
        let ebo = chi(bco, bcu, bca);
        let ebu = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<28>(_mm512_xor_si512(abo, do_));
        let bce = _mm512_rol_epi64::<20>(_mm512_xor_si512(agu, du));
        let bci = _mm512_rol_epi64::<3>(_mm512_xor_si512(aka, da));
        let bco = _mm512_rol_epi64::<45>(_mm512_xor_si512(ame, de));
        let bcu = _mm512_rol_epi64::<61>(_mm512_xor_si512(asi, di));
        let ega = chi(bca, bce, bci);
        let ege = chi(bce, bci, bco);
        let egi = chi(bci, bco, bcu);
        let ego = chi(bco, bcu, bca);
        let egu = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<1>(_mm512_xor_si512(abe, de));
        let bce = _mm512_rol_epi64::<6>(_mm512_xor_si512(agi, di));
        let bci = _mm512_rol_epi64::<25>(_mm512_xor_si512(ako, do_));
        let bco = _mm512_rol_epi64::<8>(_mm512_xor_si512(amu, du));
        let bcu = _mm512_rol_epi64::<18>(_mm512_xor_si512(asa, da));
        let eka = chi(bca, bce, bci);
        let eke = chi(bce, bci, bco);
        let eki = chi(bci, bco, bcu);
        let eko = chi(bco, bcu, bca);
        let eku = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<27>(_mm512_xor_si512(abu, du));
        let bce = _mm512_rol_epi64::<36>(_mm512_xor_si512(aga, da));
        let bci = _mm512_rol_epi64::<10>(_mm512_xor_si512(ake, de));
        let bco = _mm512_rol_epi64::<15>(_mm512_xor_si512(ami, di));
        let bcu = _mm512_rol_epi64::<56>(_mm512_xor_si512(aso, do_));
        let ema = chi(bca, bce, bci);
        let eme = chi(bce, bci, bco);
        let emi = chi(bci, bco, bcu);
        let emo = chi(bco, bcu, bca);
        let emu = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<62>(_mm512_xor_si512(abi, di));
        let bce = _mm512_rol_epi64::<55>(_mm512_xor_si512(ago, do_));
        let bci = _mm512_rol_epi64::<39>(_mm512_xor_si512(aku, du));
        let bco = _mm512_rol_epi64::<41>(_mm512_xor_si512(ama, da));
        let bcu = _mm512_rol_epi64::<2>(_mm512_xor_si512(ase, de));
        let esa = chi(bca, bce, bci);
        let ese = chi(bce, bci, bco);
        let esi = chi(bci, bco, bcu);
        let eso = chi(bco, bcu, bca);
        let esu = chi(bcu, bca, bce);

        // Round 1
        let bca = xor3(xor3(eba, ega, eka), ema, esa);
        let bce = xor3(xor3(ebe, ege, eke), eme, ese);
        let bci = xor3(xor3(ebi, egi, eki), emi, esi);
        let bco = xor3(xor3(ebo, ego, eko), emo, eso);
        let bcu = xor3(xor3(ebu, egu, eku), emu, esu);

        let da = _mm512_xor_si512(bcu, _mm512_rol_epi64::<1>(bce));
        let de = _mm512_xor_si512(bca, _mm512_rol_epi64::<1>(bci));
        let di = _mm512_xor_si512(bce, _mm512_rol_epi64::<1>(bco));
        let do_ = _mm512_xor_si512(bci, _mm512_rol_epi64::<1>(bcu));
        let du = _mm512_xor_si512(bco, _mm512_rol_epi64::<1>(bca));

        let bca = _mm512_xor_si512(eba, da);
        let bce = _mm512_rol_epi64::<44>(_mm512_xor_si512(ege, de));
        let bci = _mm512_rol_epi64::<43>(_mm512_xor_si512(eki, di));
        let bco = _mm512_rol_epi64::<21>(_mm512_xor_si512(emo, do_));
        let bcu = _mm512_rol_epi64::<14>(_mm512_xor_si512(esu, du));
        aba = _mm512_xor_si512(chi(bca, bce, bci), _mm512_set1_epi64(KECCAK_RC[round + 1] as i64));
        abe = chi(bce, bci, bco);
        abi = chi(bci, bco, bcu);
        abo = chi(bco, bcu, bca);
        abu = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<28>(_mm512_xor_si512(ebo, do_));
        let bce = _mm512_rol_epi64::<20>(_mm512_xor_si512(egu, du));
        let bci = _mm512_rol_epi64::<3>(_mm512_xor_si512(eka, da));
        let bco = _mm512_rol_epi64::<45>(_mm512_xor_si512(eme, de));
        let bcu = _mm512_rol_epi64::<61>(_mm512_xor_si512(esi, di));
        aga = chi(bca, bce, bci);
        age = chi(bce, bci, bco);
        agi = chi(bci, bco, bcu);
        ago = chi(bco, bcu, bca);
        agu = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<1>(_mm512_xor_si512(ebe, de));
        let bce = _mm512_rol_epi64::<6>(_mm512_xor_si512(egi, di));
        let bci = _mm512_rol_epi64::<25>(_mm512_xor_si512(eko, do_));
        let bco = _mm512_rol_epi64::<8>(_mm512_xor_si512(emu, du));
        let bcu = _mm512_rol_epi64::<18>(_mm512_xor_si512(esa, da));
        aka = chi(bca, bce, bci);
        ake = chi(bce, bci, bco);
        aki = chi(bci, bco, bcu);
        ako = chi(bco, bcu, bca);
        aku = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<27>(_mm512_xor_si512(ebu, du));
        let bce = _mm512_rol_epi64::<36>(_mm512_xor_si512(ega, da));
        let bci = _mm512_rol_epi64::<10>(_mm512_xor_si512(eke, de));
        let bco = _mm512_rol_epi64::<15>(_mm512_xor_si512(emi, di));
        let bcu = _mm512_rol_epi64::<56>(_mm512_xor_si512(eso, do_));
        ama = chi(bca, bce, bci);
        ame = chi(bce, bci, bco);
        ami = chi(bci, bco, bcu);
        amo = chi(bco, bcu, bca);
        amu = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<62>(_mm512_xor_si512(ebi, di));
        let bce = _mm512_rol_epi64::<55>(_mm512_xor_si512(ego, do_));
        let bci = _mm512_rol_epi64::<39>(_mm512_xor_si512(eku, du));
        let bco = _mm512_rol_epi64::<41>(_mm512_xor_si512(ema, da));
        let bcu = _mm512_rol_epi64::<2>(_mm512_xor_si512(ese, de));
        asa = chi(bca, bce, bci);
        ase = chi(bce, bci, bco);
        asi = chi(bci, bco, bcu);
        aso = chi(bco, bcu, bca);
        asu = chi(bcu, bca, bce);
    }

    st[0] = aba;  st[1] = abe;  st[2] = abi;  st[3] = abo;  st[4] = abu;
    st[5] = aga;  st[6] = age;  st[7] = agi;  st[8] = ago;  st[9] = agu;
    st[10] = aka; st[11] = ake; st[12] = aki; st[13] = ako; st[14] = aku;
    st[15] = ama; st[16] = ame; st[17] = ami; st[18] = amo; st[19] = amu;
    st[20] = asa; st[21] = ase; st[22] = asi; st[23] = aso; st[24] = asu;
}

/// Load 8 lanes of 17 u64 words (136 bytes) from per-lane byte buffers and XOR into st[0..17].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn xor_blocks_8x(st: &mut [__m512i; 25], blocks: &[[u8; SHAKE256_RATE]; 8]) {
    for w in 0..17 {
        let off = w * 8;
        let v = _mm512_set_epi64(
            u64::from_le_bytes(blocks[7][off..off + 8].try_into().unwrap()) as i64,
            u64::from_le_bytes(blocks[6][off..off + 8].try_into().unwrap()) as i64,
            u64::from_le_bytes(blocks[5][off..off + 8].try_into().unwrap()) as i64,
            u64::from_le_bytes(blocks[4][off..off + 8].try_into().unwrap()) as i64,
            u64::from_le_bytes(blocks[3][off..off + 8].try_into().unwrap()) as i64,
            u64::from_le_bytes(blocks[2][off..off + 8].try_into().unwrap()) as i64,
            u64::from_le_bytes(blocks[1][off..off + 8].try_into().unwrap()) as i64,
            u64::from_le_bytes(blocks[0][off..off + 8].try_into().unwrap()) as i64,
        );
        st[w] = _mm512_xor_si512(st[w], v);
    }
}

/// Extract 64 bytes (8 u64 words) for a single lane from st[0..8].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn extract_64_lane(st: &[__m512i; 25], lane: usize, out: &mut [u8; 64]) {
    let mut tmp = [0u64; 8];
    for w in 0..8 {
        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, st[w]);
        out[w * 8..w * 8 + 8].copy_from_slice(&tmp[lane].to_le_bytes());
    }
}

/// 8-way AVX-512 SHAKE256(pk) -> 64-byte hashed_pk for 8 public keys of length PK_BYTES (897).
/// 897 = 6 * 136 + 81 (7 uniform blocks across all 8 lanes).
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn shake256_8x_pk(
    pks: [&[u8]; 8],
    active: [bool; 8],
    out: &mut [[u8; MU_BYTES]; 8],
) {
    let zero = _mm512_setzero_si512();
    let mut st = [zero; 25];
    let dummy = [0u8; PK_BYTES];

    // 6 full 136-byte blocks
    for blk in 0..6 {
        let base = blk * SHAKE256_RATE;
        for w in 0..17 {
            let off = base + w * 8;
            let mut vals = [0i64; 8];
            for lane in 0..8 {
                let src = if active[lane] { pks[lane] } else { &dummy[..] };
                vals[lane] = u64::from_le_bytes(src[off..off + 8].try_into().unwrap()) as i64;
            }
            let v = _mm512_loadu_si512(vals.as_ptr() as *const __m512i);
            st[w] = _mm512_xor_si512(st[w], v);
        }
        keccak_f1600_8x(&mut st);
    }

    // Final block: remaining 81 bytes (bytes 816..897) + 0x1F at index 81 + 0x80 at index 135
    let mut last_blocks = [[0u8; SHAKE256_RATE]; 8];
    for lane in 0..8 {
        if active[lane] {
            last_blocks[lane][..81].copy_from_slice(&pks[lane][816..897]);
            last_blocks[lane][81] = 0x1F;
            last_blocks[lane][SHAKE256_RATE - 1] = 0x80;
        }
    }
    xor_blocks_8x(&mut st, &last_blocks);
    keccak_f1600_8x(&mut st);

    // Extract 64 bytes per lane
    let mut words = [[0u64; 8]; 8];
    for w in 0..8 {
        _mm512_storeu_si512(words[w].as_mut_ptr() as *mut __m512i, st[w]);
    }
    for lane in 0..8 {
        if active[lane] {
            for w in 0..8 {
                out[lane][w * 8..w * 8 + 8].copy_from_slice(&words[w][lane].to_le_bytes());
            }
        }
    }
}

/// Fill a single 136-byte block from the logical stream:
///   hashed_pk (64B) || [0x00, ctx.len() as u8] (2B) || ctx || msg
#[inline]
fn fill_mu_block(
    hashed_pk: &[u8; 64],
    ctx: &[u8],
    msg: &[u8],
    blk: usize,
    dst: &mut [u8; SHAKE256_RATE],
) -> bool {
    let total = 66 + ctx.len() + msg.len();
    let start = blk * SHAKE256_RATE;
    let end = (start + SHAKE256_RATE).min(total);
    let len = end.saturating_sub(start);

    if len < SHAKE256_RATE {
        dst[len..].fill(0);
    }

    let hdr = [0u8, ctx.len() as u8];
    let segs: [&[u8]; 4] = [hashed_pk, &hdr, ctx, msg];
    let mut pos = 0usize;
    let mut seg_start = 0usize;
    for seg in segs {
        let seg_end = seg_start + seg.len();
        if seg_end > start && seg_start < end {
            let copy_start = start.max(seg_start);
            let copy_end = end.min(seg_end);
            let n = copy_end - copy_start;
            dst[pos..pos + n].copy_from_slice(&seg[copy_start - seg_start..copy_end - seg_start]);
            pos += n;
        }
        seg_start = seg_end;
    }

    let is_last = total < start + SHAKE256_RATE;
    if is_last {
        dst[total - start] ^= 0x1F;
        dst[SHAKE256_RATE - 1] ^= 0x80;
    }
    is_last
}

/// 8-way AVX-512 SHAKE256 for FN-DSA message representative mu:
///   mu = SHAKE256(hashed_pk || 0x00 || len(ctx) || ctx || msg) (64 bytes).
/// Handles arbitrary per-lane message and context lengths without lane cross-talk.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn shake256_8x_mu(
    hashed_pks: &[[u8; MU_BYTES]; 8],
    ctxs: [&[u8]; 8],
    msgs: [&[u8]; 8],
    active: [bool; 8],
    out: &mut [[u8; MU_BYTES]; 8],
) {
    let mut nblocks = [0usize; 8];
    let mut max_blocks = 0usize;
    for lane in 0..8 {
        if active[lane] {
            let total = 66 + ctxs[lane].len() + msgs[lane].len();
            let nb = (total / SHAKE256_RATE) + 1;
            nblocks[lane] = nb;
            if nb > max_blocks {
                max_blocks = nb;
            }
        }
    }
    if max_blocks == 0 {
        return;
    }

    let zero = _mm512_setzero_si512();
    let mut st = [zero; 25];
    let mut blocks = [[0u8; SHAKE256_RATE]; 8];

    for blk in 0..max_blocks {
        let mut finished = [false; 8];
        for lane in 0..8 {
            if blk < nblocks[lane] {
                finished[lane] = fill_mu_block(
                    &hashed_pks[lane],
                    ctxs[lane],
                    msgs[lane],
                    blk,
                    &mut blocks[lane],
                );
            } else {
                blocks[lane].fill(0);
            }
        }
        xor_blocks_8x(&mut st, &blocks);
        keccak_f1600_8x(&mut st);

        for lane in 0..8 {
            if finished[lane] {
                extract_64_lane(&st, lane, &mut out[lane]);
            }
        }
    }
}

/// 8-way AVX-512 lockstep hash_to_point:
///   c = hash_to_point(nonce (40B) || mu (64B)) mod 12289.
///
/// Squeezing is 100% lockstep across all 8 lanes (while counts.iter().any(|&c| c < N)).
/// Inactive lanes start with counts[lane] = N so they never trigger extra squeezes.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn hash_to_point_8x(
    nonces: &[[u8; NONCE_BYTES]; 8],
    mus: &[[u8; MU_BYTES]; 8],
    active: [bool; 8],
    cs: &mut [[u16; N]; 8],
) {
    let mut counts = [N; 8];
    let mut any_active = false;
    for lane in 0..8 {
        if active[lane] {
            counts[lane] = 0;
            any_active = true;
        }
    }
    if !any_active {
        return;
    }

    let zero = _mm512_setzero_si512();
    let mut st = [zero; 25];

    // 40 + 64 = 104 bytes = 13 u64 words.
    for w in 0..5 {
        let off = w * 8;
        let mut vals = [0i64; 8];
        for lane in 0..8 {
            if active[lane] {
                vals[lane] = u64::from_le_bytes(nonces[lane][off..off + 8].try_into().unwrap()) as i64;
            }
        }
        st[w] = _mm512_loadu_si512(vals.as_ptr() as *const __m512i);
    }
    for w in 0..8 {
        let off = w * 8;
        let mut vals = [0i64; 8];
        for lane in 0..8 {
            if active[lane] {
                vals[lane] = u64::from_le_bytes(mus[lane][off..off + 8].try_into().unwrap()) as i64;
            }
        }
        st[5 + w] = _mm512_loadu_si512(vals.as_ptr() as *const __m512i);
    }
    st[13] = _mm512_set1_epi64(0x0000_0000_0000_001Fi64);
    st[16] = _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64);

    let mut words = [[0u64; 8]; 17];
    while counts.iter().any(|&c| c < N) {
        keccak_f1600_8x(&mut st);
        for w in 0..17 {
            _mm512_storeu_si512(words[w].as_mut_ptr() as *mut __m512i, st[w]);
        }
        for lane in 0..8 {
            let mut cnt = counts[lane];
            if cnt >= N {
                continue;
            }
            'lane_block: for w in 0..17 {
                let mut v = words[w][lane];
                for _ in 0..4 {
                    let mut x = (v & 0xFFFF) as u16;
                    v >>= 16;
                    if x < 61445 {
                        while x >= 12289 {
                            x -= 12289;
                        }
                        cs[lane][cnt] = x;
                        cnt += 1;
                        if cnt == N {
                            break 'lane_block;
                        }
                    }
                }
            }
            counts[lane] = cnt;
        }
    }
}
