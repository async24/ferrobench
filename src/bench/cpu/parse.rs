//! Validating JSON parser: byte-at-a-time scanning, deeply data-dependent
//! control flow and recursion, typical of parsers, interpreters and
//! web-server workloads.
//!
//! A fresh ~2 MiB document is generated for every iteration (untimed). The
//! generator records exactly what the document contains, and
//! **verification** checks the parser found the same counts and sums.

use std::io::Write;

use super::CpuKernel;
use crate::harness::Unit;
use crate::rng::{Rng, mix64};

const DOC_LEN: usize = 2 << 20;
const PASSES: usize = 16;

/// Tally of everything found in a document.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Objects.
    pub objects: u64,
    /// Arrays.
    pub arrays: u64,
    /// Object keys.
    pub keys: u64,
    /// String values (not keys).
    pub strings: u64,
    /// Numbers.
    pub numbers: u64,
    /// `true` / `false`.
    pub bools: u64,
    /// `null`.
    pub nulls: u64,
    /// Sum of all numbers in hundredths (fixed-point, wrapping).
    pub num_sum_centi: i64,
    /// Decoded byte length of all string values.
    pub str_bytes: u64,
}

impl Stats {
    fn checksum(&self) -> u64 {
        [
            self.objects,
            self.arrays,
            self.keys,
            self.strings,
            self.numbers,
            self.bools,
            self.nulls,
            self.num_sum_centi as u64,
            self.str_bytes,
        ]
        .iter()
        .fold(0u64, |a, &v| mix64(a ^ v))
    }
}

type PResult<T> = Result<T, usize>;

struct Parser<'a> {
    d: &'a [u8],
    i: usize,
    st: Stats,
}

impl Parser<'_> {
    #[inline]
    fn peek(&self) -> PResult<u8> {
        self.d.get(self.i).copied().ok_or(self.i)
    }

    #[inline]
    fn ws(&mut self) {
        while let Some(&c) = self.d.get(self.i) {
            if c == b' ' || c == b'\n' || c == b'\t' || c == b'\r' {
                self.i += 1;
            } else {
                break;
            }
        }
    }

    fn expect(&mut self, c: u8) -> PResult<()> {
        if self.peek()? == c {
            self.i += 1;
            Ok(())
        } else {
            Err(self.i)
        }
    }

    fn literal(&mut self, lit: &[u8]) -> PResult<()> {
        if self.d.get(self.i..self.i + lit.len()) == Some(lit) {
            self.i += lit.len();
            Ok(())
        } else {
            Err(self.i)
        }
    }

    fn value(&mut self) -> PResult<()> {
        self.ws();
        match self.peek()? {
            b'{' => self.object(),
            b'[' => self.array(),
            b'"' => {
                let n = self.string()?;
                self.st.strings += 1;
                self.st.str_bytes += n;
                Ok(())
            }
            b't' => {
                self.literal(b"true")?;
                self.st.bools += 1;
                Ok(())
            }
            b'f' => {
                self.literal(b"false")?;
                self.st.bools += 1;
                Ok(())
            }
            b'n' => {
                self.literal(b"null")?;
                self.st.nulls += 1;
                Ok(())
            }
            b'-' | b'0'..=b'9' => self.number(),
            _ => Err(self.i),
        }
    }

    fn object(&mut self) -> PResult<()> {
        self.expect(b'{')?;
        self.st.objects += 1;
        self.ws();
        if self.peek()? == b'}' {
            self.i += 1;
            return Ok(());
        }
        loop {
            self.ws();
            self.string()?;
            self.st.keys += 1;
            self.ws();
            self.expect(b':')?;
            self.value()?;
            self.ws();
            match self.peek()? {
                b',' => self.i += 1,
                b'}' => {
                    self.i += 1;
                    return Ok(());
                }
                _ => return Err(self.i),
            }
        }
    }

    fn array(&mut self) -> PResult<()> {
        self.expect(b'[')?;
        self.st.arrays += 1;
        self.ws();
        if self.peek()? == b']' {
            self.i += 1;
            return Ok(());
        }
        loop {
            self.value()?;
            self.ws();
            match self.peek()? {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    return Ok(());
                }
                _ => return Err(self.i),
            }
        }
    }

    /// Parses a string and returns its decoded length in bytes (escapes
    /// count as one).
    fn string(&mut self) -> PResult<u64> {
        self.expect(b'"')?;
        let mut n = 0u64;
        loop {
            match self.peek()? {
                b'"' => {
                    self.i += 1;
                    return Ok(n);
                }
                b'\\' => {
                    self.i += 1;
                    match self.peek()? {
                        b'u' => {
                            let hex = self.d.get(self.i + 1..self.i + 5).ok_or(self.i)?;
                            if !hex.iter().all(u8::is_ascii_hexdigit) {
                                return Err(self.i);
                            }
                            self.i += 5;
                        }
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => self.i += 1,
                        _ => return Err(self.i),
                    }
                    n += 1;
                }
                c if c < 0x20 => return Err(self.i),
                _ => {
                    self.i += 1;
                    n += 1;
                }
            }
        }
    }

    fn digits(&mut self) -> PResult<(i64, usize)> {
        let start = self.i;
        let mut v = 0i64;
        while let Some(&c) = self.d.get(self.i) {
            if c.is_ascii_digit() {
                v = v.wrapping_mul(10).wrapping_add((c - b'0') as i64);
                self.i += 1;
            } else {
                break;
            }
        }
        if self.i == start { Err(self.i) } else { Ok((v, self.i - start)) }
    }

    fn number(&mut self) -> PResult<()> {
        let neg = self.peek()? == b'-';
        if neg {
            self.i += 1;
        }
        let (int, _) = self.digits()?;
        let mut frac = 0i64;
        if self.d.get(self.i) == Some(&b'.') {
            self.i += 1;
            let start = self.i;
            let mut fd = 0;
            while let Some(&c) = self.d.get(self.i) {
                if !c.is_ascii_digit() {
                    break;
                }
                if fd < 2 {
                    frac = frac * 10 + (c - b'0') as i64;
                    fd += 1;
                }
                self.i += 1;
            }
            if self.i == start {
                return Err(self.i);
            }
            while fd < 2 {
                frac *= 10;
                fd += 1;
            }
        } else {
            frac = 0;
        }
        if matches!(self.d.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.d.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            self.digits()?;
        }
        let c = int.wrapping_mul(100).wrapping_add(frac);
        self.st.num_sum_centi =
            self.st.num_sum_centi.wrapping_add(if neg { c.wrapping_neg() } else { c });
        self.st.numbers += 1;
        Ok(())
    }
}

/// Parses `doc`, returning its [`Stats`] or the byte offset of a syntax
/// error.
pub fn parse(doc: &[u8]) -> Result<Stats, usize> {
    let mut p = Parser { d: doc, i: 0, st: Stats::default() };
    p.value()?;
    p.ws();
    if p.i != doc.len() {
        return Err(p.i);
    }
    Ok(p.st)
}

fn gen_ws(r: &mut Rng, d: &mut Vec<u8>) {
    match r.below(8) {
        0 => d.push(b'\n'),
        1 => d.extend_from_slice(b"  "),
        2 => d.push(b' '),
        _ => {}
    }
}

fn gen_key(r: &mut Rng, d: &mut Vec<u8>, st: &mut Stats, k: &str) {
    gen_ws(r, d);
    d.push(b'"');
    d.extend_from_slice(k.as_bytes());
    d.push(b'"');
    st.keys += 1;
    d.push(b':');
    gen_ws(r, d);
}

fn gen_string(r: &mut Rng, d: &mut Vec<u8>, st: &mut Stats) {
    d.push(b'"');
    let len = 3 + r.below(10);
    for _ in 0..len {
        if r.below(32) == 0 {
            match r.below(3) {
                0 => d.extend_from_slice(b"\\n"),
                1 => d.extend_from_slice(b"\\\""),
                _ => d.extend_from_slice(b"\\u00e9"),
            }
        } else {
            d.push(b'a' + r.below(26) as u8);
        }
        st.str_bytes += 1;
    }
    d.push(b'"');
    st.strings += 1;
}

fn gen_int(r: &mut Rng, d: &mut Vec<u8>, st: &mut Stats, max: u64) {
    let v = r.below(max) as i64;
    write!(d, "{v}").expect("write to Vec");
    st.numbers += 1;
    st.num_sum_centi = st.num_sum_centi.wrapping_add(v * 100);
}

fn gen_decimal(r: &mut Rng, d: &mut Vec<u8>, st: &mut Stats) {
    let neg = r.below(2) == 0;
    let ip = r.below(1000) as i64;
    let fp = r.below(100) as i64;
    write!(d, "{}{ip}.{fp:02}", if neg { "-" } else { "" }).expect("write to Vec");
    st.numbers += 1;
    let c = ip * 100 + fp;
    st.num_sum_centi = st.num_sum_centi.wrapping_add(if neg { -c } else { c });
}

fn gen_record(r: &mut Rng, d: &mut Vec<u8>, st: &mut Stats) {
    d.push(b'{');
    st.objects += 1;
    gen_key(r, d, st, "id");
    gen_int(r, d, st, 1_000_000);
    d.push(b',');
    gen_key(r, d, st, "name");
    gen_string(r, d, st);
    d.push(b',');
    gen_key(r, d, st, "score");
    gen_decimal(r, d, st);
    d.push(b',');
    gen_key(r, d, st, "tags");
    d.push(b'[');
    st.arrays += 1;
    for t in 0..r.below(4) {
        if t > 0 {
            d.push(b',');
            gen_ws(r, d);
        }
        gen_string(r, d, st);
    }
    d.push(b']');
    d.push(b',');
    gen_key(r, d, st, "active");
    d.extend_from_slice(if r.below(2) == 0 { b"true" } else { b"false" });
    st.bools += 1;
    d.push(b',');
    gen_key(r, d, st, "parent");
    if r.below(3) == 0 {
        d.extend_from_slice(b"null");
        st.nulls += 1;
    } else {
        gen_int(r, d, st, 1000);
    }
    d.push(b',');
    gen_key(r, d, st, "meta");
    d.push(b'{');
    st.objects += 1;
    gen_key(r, d, st, "w");
    gen_int(r, d, st, 4096);
    d.push(b',');
    gen_key(r, d, st, "h");
    gen_int(r, d, st, 4096);
    gen_ws(r, d);
    d.push(b'}');
    gen_ws(r, d);
    d.push(b'}');
}

/// Generates a JSON document of roughly `target` bytes and the [`Stats`] a
/// correct parser must report for it.
pub fn generate(r: &mut Rng, d: &mut Vec<u8>, target: usize) -> Stats {
    d.clear();
    let mut st = Stats::default();
    d.push(b'[');
    st.arrays += 1;
    let mut first = true;
    while d.len() < target {
        if !first {
            d.push(b',');
        }
        first = false;
        gen_ws(r, d);
        gen_record(r, d, &mut st);
    }
    gen_ws(r, d);
    d.push(b']');
    st
}

/// Parses a freshly generated ~2 MiB document `PASSES` times.
pub struct ParseKernel {
    doc: Vec<u8>,
    expected: Stats,
    last: Result<Stats, usize>,
}

impl CpuKernel for ParseKernel {
    const ID: &'static str = "parse";
    const NAME: &'static str = "JSON parse";
    const UNIT: Unit = Unit::MegabytesPerSec;

    fn new(rng: &mut Rng) -> Self {
        let mut doc = Vec::with_capacity(DOC_LEN + 4096);
        let expected = generate(rng, &mut doc, DOC_LEN);
        Self { doc, expected, last: Err(0) }
    }

    fn prepare(&mut self, seed: u64) {
        self.expected = generate(&mut Rng::new(seed), &mut self.doc, DOC_LEN);
    }

    fn run(&mut self) -> u64 {
        let mut acc = 0u64;
        for _ in 0..PASSES {
            self.last = parse(std::hint::black_box(&self.doc));
            acc = mix64(acc ^ self.last.map_or(u64::MAX, |s| s.checksum()));
        }
        acc
    }

    fn work(&self) -> f64 {
        // Documents vary slightly in length; DOC_LEN is the nominal size and
        // overshoots by < 0.01 %.
        (DOC_LEN * PASSES) as f64
    }

    fn verify(&mut self, _seed: u64, _checksum: u64) -> Result<(), String> {
        match self.last {
            Err(at) => Err(format!("parser rejected valid document at byte {at}")),
            Ok(st) if st != self.expected => {
                Err(format!("parser stats {st:?} differ from generator {:?}", self.expected))
            }
            Ok(_) => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_agrees_with_generator() {
        for seed in 0..20 {
            let mut d = Vec::new();
            let want = generate(&mut Rng::new(seed), &mut d, 50_000);
            assert_eq!(parse(&d), Ok(want), "seed {seed}");
        }
    }

    #[test]
    fn rejects_invalid() {
        for bad in [&b"{"[..], b"[1,]", b"{\"a\" 1}", b"\"abc", b"tru", b"[1] x", b"-"] {
            assert!(parse(bad).is_err(), "{:?}", String::from_utf8_lossy(bad));
        }
    }

    #[test]
    fn numbers() {
        let s = parse(b"[1, -2.5, 0.05, 3e2, 10.999]").unwrap();
        assert_eq!(s.numbers, 5);
        assert_eq!(s.num_sum_centi, 100 - 250 + 5 + 300 + 1099);
    }
}
