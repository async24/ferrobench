//! LZ77-style compression (LZ4-like greedy matcher): hashing, unpredictable
//! branches and byte-granular memory access, typical of compression,
//! deduplication and text-processing software.
//!
//! **Verification** decompresses the output and compares it byte-for-byte
//! with the input, an independent check that the work was really done.

use super::CpuKernel;
use crate::harness::Unit;
use crate::rng::{Rng, mix64};

const DATA_LEN: usize = 4 << 20;
const PASSES: usize = 4;
const PASS_SHIFT: usize = 4096;
const HASH_BITS: u32 = 14;
const MIN_MATCH: usize = 4;

#[inline]
fn read_u32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

fn write_len(out: &mut Vec<u8>, mut v: usize) {
    while v >= 255 {
        out.push(255);
        v -= 255;
    }
    out.push(v as u8);
}

fn emit_sequence(out: &mut Vec<u8>, lits: &[u8], offset: usize, mlen: usize) {
    let ll = lits.len();
    let ml = mlen - MIN_MATCH;
    out.push(((ll.min(15) as u8) << 4) | ml.min(15) as u8);
    if ll >= 15 {
        write_len(out, ll - 15);
    }
    out.extend_from_slice(lits);
    out.extend_from_slice(&(offset as u16).to_le_bytes());
    if ml >= 15 {
        write_len(out, ml - 15);
    }
}

fn emit_last(out: &mut Vec<u8>, lits: &[u8]) {
    let ll = lits.len();
    out.push((ll.min(15) as u8) << 4);
    if ll >= 15 {
        write_len(out, ll - 15);
    }
    out.extend_from_slice(lits);
}

/// Compresses `input` into `out` (cleared first). `table` is scratch space.
pub fn compress(input: &[u8], table: &mut [u32], out: &mut Vec<u8>) {
    out.clear();
    table.fill(0);
    let n = input.len();
    if n < 16 {
        emit_last(out, input);
        return;
    }
    let limit = n - 12;
    let mut anchor = 0;
    let mut ip = 0;
    while ip < limit {
        let seq = read_u32(input, ip);
        let h = (seq.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize;
        let cand = table[h] as usize;
        table[h] = ip as u32;
        if cand < ip && ip - cand <= 65535 && read_u32(input, cand) == seq {
            let mut mlen = MIN_MATCH;
            while ip + mlen < limit && input[cand + mlen] == input[ip + mlen] {
                mlen += 1;
            }
            emit_sequence(out, &input[anchor..ip], ip - cand, mlen);
            ip += mlen;
            anchor = ip;
        } else {
            ip += 1;
        }
    }
    emit_last(out, &input[anchor..]);
}

/// Decompresses data produced by [`compress`].
pub fn decompress(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let err = |i: usize| format!("corrupt stream at byte {i}");
    let mut out = Vec::with_capacity(expected_len);
    let mut i = 0usize;
    let byte = |i: usize| src.get(i).copied().ok_or_else(|| err(i));
    loop {
        let token = byte(i)?;
        i += 1;
        let mut ll = (token >> 4) as usize;
        if ll == 15 {
            loop {
                let b = byte(i)?;
                i += 1;
                ll += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        let lits = src.get(i..i + ll).ok_or_else(|| err(i))?;
        out.extend_from_slice(lits);
        i += ll;
        if i == src.len() {
            break;
        }
        let off = u16::from_le_bytes([byte(i)?, byte(i + 1)?]) as usize;
        i += 2;
        if off == 0 || off > out.len() {
            return Err(err(i));
        }
        let mut ml = (token & 15) as usize;
        if ml == 15 {
            loop {
                let b = byte(i)?;
                i += 1;
                ml += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        ml += MIN_MATCH;
        let start = out.len() - off;
        for k in 0..ml {
            let b = out[start + k];
            out.push(b);
        }
    }
    Ok(out)
}

/// Seed of the fixed vocabulary. The vocabulary is constant so the
/// statistical character of the text (and thus the cost of compressing it)
/// is the same on every run; the word *sequence* is random per run.
const VOCAB_SEED: u64 = 0x6c7a_766f_6361_6221;

/// Generates compressible, text-like data: words from a fixed vocabulary
/// drawn in a random order with a skewed (Zipf-like) distribution.
pub fn gen_text(rng: &mut Rng, len: usize) -> Vec<u8> {
    let mut vr = Rng::new(VOCAB_SEED);
    let vocab: Vec<Vec<u8>> = (0..4096)
        .map(|_| {
            let l = 2 + vr.below(9) as usize;
            (0..l).map(|_| b'a' + vr.below(26) as u8).collect()
        })
        .collect();
    let mut out = Vec::with_capacity(len + 16);
    while out.len() < len {
        let r = rng.next_f64();
        let idx = ((r * r * r) * 4096.0) as usize;
        out.extend_from_slice(&vocab[idx.min(4095)]);
        out.push(match rng.below(20) {
            0 => b'\n',
            1 => b',',
            _ => b' ',
        });
    }
    out.truncate(len);
    out
}

/// Compresses a 4 MiB text buffer `PASSES` times from shifted offsets.
pub struct LzKernel {
    data: Vec<u8>,
    table: Vec<u32>,
    out: Vec<u8>,
}

impl CpuKernel for LzKernel {
    const ID: &'static str = "lz";
    const NAME: &'static str = "LZ compression";
    const UNIT: Unit = Unit::MegabytesPerSec;

    fn new(rng: &mut Rng) -> Self {
        Self {
            data: gen_text(rng, DATA_LEN),
            table: vec![0; 1 << HASH_BITS],
            out: Vec::with_capacity(DATA_LEN),
        }
    }

    fn prepare(&mut self, seed: u64) {
        // Mutate a few bytes so every iteration's input is unique.
        let mut r = Rng::new(seed);
        for _ in 0..64 {
            let i = r.below(DATA_LEN as u64) as usize;
            self.data[i] = b'a' + r.below(26) as u8;
        }
    }

    fn run(&mut self) -> u64 {
        let mut acc = 0u64;
        for p in 0..PASSES {
            compress(&self.data[p * PASS_SHIFT..], &mut self.table, &mut self.out);
            let tail = self.out.len().saturating_sub(8);
            let last = u64::from_le_bytes(self.out[tail..].try_into().unwrap_or([0; 8]));
            acc = mix64(acc ^ self.out.len() as u64 ^ last);
        }
        acc
    }

    fn work(&self) -> f64 {
        (0..PASSES).map(|p| DATA_LEN - p * PASS_SHIFT).sum::<usize>() as f64
    }

    fn verify(&mut self, _seed: u64, _checksum: u64) -> Result<(), String> {
        // `out` holds the last pass. Decompress and compare.
        let input = &self.data[(PASSES - 1) * PASS_SHIFT..];
        let round = decompress(&self.out, input.len())?;
        if round != input {
            return Err("decompressed output does not match input".into());
        }
        let ratio = self.out.len() as f64 / input.len() as f64;
        if ratio > 0.9 {
            return Err(format!("implausible compression ratio {ratio:.2}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_text() {
        let data = gen_text(&mut Rng::new(5), 200_000);
        let mut t = vec![0; 1 << HASH_BITS];
        let mut out = Vec::new();
        compress(&data, &mut t, &mut out);
        assert!(out.len() < data.len());
        assert_eq!(decompress(&out, data.len()).unwrap(), data);
    }

    #[test]
    fn roundtrip_edge_cases() {
        let mut t = vec![0; 1 << HASH_BITS];
        let mut out = Vec::new();
        let mut rnd = vec![0u8; 5000];
        Rng::new(1).fill_bytes(&mut rnd);
        for data in [vec![], vec![1u8; 5], vec![7u8; 100_000], rnd] {
            compress(&data, &mut t, &mut out);
            assert_eq!(decompress(&out, data.len()).unwrap(), data);
        }
    }
}
