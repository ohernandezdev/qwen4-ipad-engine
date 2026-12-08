//! CPU dequantization for the few tensors the engine reads on the CPU: token embeddings and
//! Engram rows (IQ4_NL), and small F32/F16/BF16 vectors (norms, convolution weights).

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            // subnormal: normalise
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xff << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

fn iq4_nl(raw: &[u8], out: &mut Vec<f32>) {
    for blk in raw.chunks_exact(18) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let base = out.len();
        out.resize(base + 32, 0.0);
        for j in 0..16 {
            out[base + j] = d * KVALUES_IQ4NL[(qs[j] & 15) as usize] as f32;
            out[base + j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
        }
    }
}

fn q6_k(raw: &[u8], out: &mut Vec<f32>) {
    // ggml dequantize_row_q6_K: ql[128], qh[64], scales[16] (int8), d (f16)
    for blk in raw.chunks_exact(210) {
        let (ql, qh, sc) = (&blk[0..128], &blk[128..192], &blk[192..208]);
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let base = out.len();
        out.resize(base + 256, 0.0);
        for n in 0..2 {
            let (ql, qh, sc) = (&ql[64 * n..], &qh[32 * n..], &sc[8 * n..]);
            let y = &mut out[base + 128 * n..base + 128 * (n + 1)];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                y[l] = d * (sc[is] as i8 as f32) * q1 as f32;
                y[l + 32] = d * (sc[is + 2] as i8 as f32) * q2 as f32;
                y[l + 64] = d * (sc[is + 4] as i8 as f32) * q3 as f32;
                y[l + 96] = d * (sc[is + 6] as i8 as f32) * q4 as f32;
            }
        }
    }
}

fn k_scales(sc: &[u8]) -> ([f32; 8], [f32; 8]) {
    // ggml get_scale_min_k4 for the 12 packed bytes of a Q4_K/Q5_K block
    let (mut s, mut m) = ([0f32; 8], [0f32; 8]);
    for j in 0..4 {
        s[j] = (sc[j] & 63) as f32;
        m[j] = (sc[j + 4] & 63) as f32;
        s[j + 4] = ((sc[j + 8] & 15) | ((sc[j] >> 6) << 4)) as f32;
        m[j + 4] = ((sc[j + 8] >> 4) | ((sc[j + 4] >> 6) << 4)) as f32;
    }
    (s, m)
}

fn q5_k(raw: &[u8], out: &mut Vec<f32>) {
    // 256 values / 176 bytes: d, dmin (f16), scales[12], qh[32], qs[128]
    for blk in raw.chunks_exact(176) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let (sc, mn) = k_scales(&blk[4..16]);
        let (qh, qs) = (&blk[16..48], &blk[48..176]);
        for j in 0..8 {
            for l in 0..32 {
                let lo = (qs[(j / 2) * 32 + l] >> (4 * (j & 1))) & 15;
                let hb = (qh[l] >> j) & 1;
                out.push(d * sc[j] * (lo | (hb << 4)) as f32 - dmin * mn[j]);
            }
        }
    }
}

fn q4_k(raw: &[u8], out: &mut Vec<f32>) {
    // 256 values / 144 bytes: d, dmin (f16), scales[12], qs[128]
    for blk in raw.chunks_exact(144) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let (sc, mn) = k_scales(&blk[4..16]);
        let qs = &blk[16..144];
        for j in 0..8 {
            for l in 0..32 {
                let q = (qs[(j / 2) * 32 + l] >> (4 * (j & 1))) & 15;
                out.push(d * sc[j] * q as f32 - dmin * mn[j]);
            }
        }
    }
}

/// Dequantize whole rows of a supported CPU-side type into f32.
pub fn dequant(raw: &[u8], type_id: u32) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    match type_id {
        0 => out.extend(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
        1 => out.extend(raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))),
        30 => out.extend(raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))),
        20 => iq4_nl(raw, &mut out),
        14 => q6_k(raw, &mut out),
        13 => q5_k(raw, &mut out),
        12 => q4_k(raw, &mut out),
        t => return Err(format!("CPU dequant of ggml type {t} is not implemented")),
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12); // smallest subnormal
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
    }

    #[test]
    fn iq4_nl_block() {
        let mut blk = vec![0u8; 18];
        blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1
        blk[2] = 0xF0; // low nibble 0 -> -127, high nibble 15 -> 113
        let v = dequant(&blk, 20).unwrap();
        assert_eq!(v.len(), 32);
        assert_eq!(v[0], -127.0);
        assert_eq!(v[16], 113.0);
    }
}
