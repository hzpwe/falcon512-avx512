//! Falcon-512 / FN-DSA-512 public key (14-bit) and signature (Golomb-Rice) decoders.
//! Bit-exact with Thomas Pornin's fn-dsa 0.4.0 reference implementation.

use crate::params::{B_INF, N, PK_BYTES, PK_HEADER, Q_U16, SIG_BYTES, SIG_HEADER};

/// Decode an 897-byte FN-DSA-512 verifying key into 512 centered NTT coefficients in [-6144, 6144].
/// Returns false if length, header byte (0x09), or any 14-bit coefficient (>= 12289) is invalid.
#[inline]
pub fn decode_pk(pk: &[u8], h: &mut [i16; N]) -> bool {
    if pk.len() != PK_BYTES || pk[0] != PK_HEADER {
        return false;
    }
    let d = &pk[1..]; // 896 bytes = 128 chunks of 7 bytes (4 x 14-bit coefficients)
    let mut j = 0usize;
    let mut valid = true;
    // Process first 127 chunks with fast unaligned 8-byte load
    for i in 0..127 {
        let x = u64::from_le_bytes([
            d[j], d[j + 1], d[j + 2], d[j + 3], d[j + 4], d[j + 5], d[j + 6], d[j + 7],
        ]);
        j += 7;
        let x0 = (x & 0x3FFF) as u16;
        let x1 = ((x >> 14) & 0x3FFF) as u16;
        let x2 = ((x >> 28) & 0x3FFF) as u16;
        let x3 = ((x >> 42) & 0x3FFF) as u16;
        if x0 >= Q_U16 || x1 >= Q_U16 || x2 >= Q_U16 || x3 >= Q_U16 {
            valid = false;
            break;
        }
        h[4 * i] = center_u16(x0);
        h[4 * i + 1] = center_u16(x1);
        h[4 * i + 2] = center_u16(x2);
        h[4 * i + 3] = center_u16(x3);
    }
    if !valid {
        return false;
    }
    // Last chunk (7 bytes)
    let x = u64::from_le_bytes([
        d[j], d[j + 1], d[j + 2], d[j + 3], d[j + 4], d[j + 5], d[j + 6], 0,
    ]);
    let x0 = (x & 0x3FFF) as u16;
    let x1 = ((x >> 14) & 0x3FFF) as u16;
    let x2 = ((x >> 28) & 0x3FFF) as u16;
    let x3 = ((x >> 42) & 0x3FFF) as u16;
    if x0 >= Q_U16 || x1 >= Q_U16 || x2 >= Q_U16 || x3 >= Q_U16 {
        return false;
    }
    h[508] = center_u16(x0);
    h[509] = center_u16(x1);
    h[510] = center_u16(x2);
    h[511] = center_u16(x3);
    true
}

#[inline(always)]
fn center_u16(x: u16) -> i16 {
    if x > 6144 {
        (x as i16) - (Q_U16 as i16)
    } else {
        x as i16
    }
}

/// Decode a 666-byte FN-DSA-512 signature into 512 signed s2 coefficients in [-840, 840].
/// Validates signature length (666), header byte (0x39), canonical Golomb-Rice encoding,
/// rejection of "-0", L-infinity bound (|s2[i]| <= 840), and zero-padded trailing bits/bytes.
#[inline]
pub fn decode_sig_s2(sig: &[u8], s2: &mut [i16; N]) -> bool {
    if sig.len() != SIG_BYTES || sig[0] != SIG_HEADER {
        return false;
    }
    comp_decode(&sig[41..], s2)
}

/// Bit-exact Golomb-Rice decoder matching fn-dsa-comm::codec::comp_decode.
#[inline]
pub fn comp_decode(d: &[u8], v: &mut [i16; N]) -> bool {
    let mut j = 0usize;
    let mut acc = 0u32;
    let mut acc_len = 0u32;
    let max_m = B_INF as u32;

    for slot in v.iter_mut() {
        if j >= d.len() {
            return false;
        }
        acc |= (d[j] as u32) << acc_len;
        j += 1;
        let s = acc & 1;
        let m_low = (acc >> 1) & 0x7F;
        acc >>= 8;

        if acc == 0 {
            if j >= d.len() {
                return false;
            }
            acc |= (d[j] as u32) << acc_len;
            j += 1;
            acc_len += 8;
            if acc == 0 {
                return false;
            }
        }
        let tz = acc.trailing_zeros();
        let m = m_low + (tz << 7);
        if m > max_m {
            return false;
        }
        acc >>= tz + 1;
        acc_len -= tz + 1;

        // Reject "-0"
        if s != 0 && m == 0 {
            return false;
        }

        let sw = s.wrapping_neg();
        let w = (m ^ sw).wrapping_sub(sw);
        *slot = w as i16;
    }

    if acc != 0 {
        return false;
    }
    for &b in &d[j..] {
        if b != 0 {
            return false;
        }
    }
    true
}
