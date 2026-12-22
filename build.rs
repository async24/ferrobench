//! Build script: records the compiler version, target triple and profile so
//! that every report says exactly how the binary that produced it was built.
//! Scores are only comparable between binaries built the same way.

use std::process::Command;

fn main() {
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let version = Command::new(&rustc)
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=FERROBENCH_RUSTC_VERSION={version}");
    println!("cargo:rustc-env=FERROBENCH_TARGET={}", std::env::var("TARGET").unwrap_or_default());
    println!("cargo:rustc-env=FERROBENCH_PROFILE={}", std::env::var("PROFILE").unwrap_or_default());
    println!("cargo:rerun-if-changed=build.rs");
    write_signing_key();
}

/// Embeds the report signing key of official builds (see src/submit.rs).
/// Never prints the key: build output ends up in public CI logs.
fn write_signing_key() {
    println!("cargo:rerun-if-env-changed=FERROBENCH_SIGNING_KEY");
    let value = std::env::var("FERROBENCH_SIGNING_KEY").unwrap_or_default();
    let value = value.trim();
    let key = if value.is_empty() {
        "None".to_string()
    } else {
        assert!(
            value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit()),
            "FERROBENCH_SIGNING_KEY must be 64 hex digits"
        );
        let key: Vec<u8> = (0..32)
            .map(|i| u8::from_str_radix(&value[2 * i..2 * i + 2], 16).expect("hex digits"))
            .collect();
        let mut state = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.as_nanos() as u64);
        let mask: Vec<u8> = (0..32)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (state >> 56) as u8
            })
            .collect();
        let masked: Vec<u8> = key.iter().zip(&mask).map(|(k, m)| k ^ m).collect();
        format!("Some(({masked:?}, {mask:?}))")
    };
    let out = std::env::var("OUT_DIR").expect("OUT_DIR is set by cargo");
    std::fs::write(
        std::path::Path::new(&out).join("signing_key.rs"),
        format!("const MASKED_KEY: Option<([u8; 32], [u8; 32])> = {key};\n"),
    )
    .expect("write signing_key.rs");
}
