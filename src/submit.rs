//! Signed reports and submission to the public leaderboard
//! (<https://ferrobench.dev>).
//!
//! ## Signature
//!
//! Official release builds carry an Ed25519 signing key, supplied to the
//! build as `FERROBENCH_SIGNING_KEY` (64 hex digits) and never stored in the
//! repository. They append a `signature` member to every JSON report:
//!
//! ```json
//!   "signature": "v1:<key id>:<signature>"
//! ```
//!
//! It covers every byte of the report before it, so any edit invalidates it.
//! The leaderboard accepts only correctly signed reports. Builds without a
//! key (such as local ones) work normally, but their reports are unsigned.
//!
//! A key inside a program can be extracted by a determined attacker, so this
//! stops edited reports, not reverse engineering. See `docs/ANTI_GAMING.md`.
//!
//! ## Privacy
//!
//! Nothing is sent unless the user asks for it. Signed reports leave out the
//! storage test folder, because paths often contain a user name.

use std::time::Duration;

use ed25519_dalek::{Signer, SigningKey};
use serde::Deserialize;

use crate::harness::{Category, Status};
use crate::report::Report;
use crate::runner::DEFAULT_STORAGE_MIB;
use crate::score::ScoreStatus;

/// The leaderboard's address.
pub const SERVER: &str = "https://ferrobench.dev";

/// Longest accepted nickname, in characters.
pub const MAX_NICKNAME: usize = 24;

/// Prefixed to the signed text, so signatures are valid for this use only.
const CONTEXT: &str = "ferrobench-report-v1\n";

// `const MASKED_KEY: Option<([u8; 32], [u8; 32])>`, written by build.rs. The
// mask only keeps the key from being found by searching the binary for it.
include!(concat!(env!("OUT_DIR"), "/signing_key.rs"));

fn signing_key() -> Option<SigningKey> {
    let (masked, mask) = std::hint::black_box(MASKED_KEY)?;
    Some(SigningKey::from_bytes(&std::array::from_fn(|i| masked[i] ^ mask[i])))
}

/// Whether this build can sign reports (official release builds only).
pub fn can_sign() -> bool {
    MASKED_KEY.is_some()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn sign(json: &str, key: &SigningKey) -> Result<String, String> {
    let body = json.strip_suffix("\n}").ok_or("unexpected report format")?;
    let signature = key.sign(format!("{CONTEXT}{json}").as_bytes());
    let id = hex(&key.verifying_key().to_bytes()[..4]);
    Ok(format!("{body},\n  \"signature\": \"v1:{id}:{}\"\n}}", hex(&signature.to_bytes())))
}

/// Serialises a report as JSON, signed if this build can sign.
///
/// Signed reports are made to be published, so they leave out the storage
/// test folder.
pub fn to_json(report: &Report) -> Result<String, String> {
    let pretty = |r: &Report| serde_json::to_string_pretty(r).map_err(|e| e.to_string());
    match signing_key() {
        Some(key) => {
            let mut report = report.clone();
            report.settings.storage_path.clear();
            sign(&pretty(&report)?, &key)
        }
        None => pretty(report),
    }
}

/// Checks whether a report qualifies for the leaderboard; `Err` says why
/// not. The server checks the same rules again.
pub fn eligible(report: &Report) -> Result<(), String> {
    let s = &report.settings;
    if !can_sign() {
        return Err("only official release builds can submit (this one is self-compiled)".into());
    }
    if s.quick {
        return Err("quick runs cannot be submitted".into());
    }
    if s.harness.fixed_iters.is_some()
        || s.threads != report.system.logical_threads
        || s.storage_size_bytes != DEFAULT_STORAGE_MIB << 20
    {
        return Err("only runs with the default settings can be submitted".into());
    }
    if report.summary.categories.len() != Category::ALL.len()
        || report.summary.status != ScoreStatus::Complete
        || report.results.iter().any(|r| r.status != Status::Passed)
    {
        return Err("only complete runs, with every test passed, can be submitted".into());
    }
    // A RAM disk or the OS cache would score far above any real drive.
    if report.results.iter().any(|r| r.category == Category::Storage && !r.notes.is_empty()) {
        return Err("the storage test did not measure a real drive directly; run it from \
                    another folder"
            .into());
    }
    Ok(())
}

#[derive(Deserialize)]
struct Reply {
    url: Option<String>,
    error: Option<String>,
}

/// Submits a report and returns the address of its page. Blocks until the
/// server replies. An empty nickname submits anonymously.
pub fn submit(report: &Report, nickname: &str) -> Result<String, String> {
    eligible(report)?;
    let body = serde_json::json!({
        "nickname": nickname.trim(),
        "report": to_json(report)?,
    });
    // Overridable so the submission path can be tested against a local server.
    let server = std::env::var("FERROBENCH_SERVER").unwrap_or_else(|_| SERVER.into());
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(30)))
        .http_status_as_error(false)
        .user_agent(concat!("ferrobench/", env!("CARGO_PKG_VERSION")))
        .build()
        .into();
    let mut response = agent
        .post(format!("{server}/api/submit"))
        .header("content-type", "application/json")
        .send(body.to_string())
        .map_err(|e| format!("cannot reach the leaderboard: {e}"))?;
    let status = response.status();
    let text = response.body_mut().read_to_string().map_err(|e| e.to_string())?;
    let reply: Reply = serde_json::from_str(&text)
        .map_err(|_| format!("unexpected reply from the leaderboard (HTTP {status})"))?;
    match reply {
        Reply { url: Some(url), .. } if status.is_success() => Ok(url),
        Reply { error: Some(e), .. } => Err(e),
        _ => Err(format!("unexpected reply from the leaderboard (HTTP {status})")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::{Signature, Verifier};

    #[test]
    fn signature_covers_the_whole_report() {
        let key = SigningKey::from_bytes(&[7; 32]);
        let json = "{\n  \"a\": 1,\n  \"b\": 2.5\n}";
        let signed = sign(json, &key).unwrap();
        serde_json::from_str::<serde_json::Value>(&signed).unwrap();

        // What the server does: cut the member out again and verify the rest.
        let (body, tail) = signed.split_once(",\n  \"signature\": \"v1:").unwrap();
        let sig = tail.split_once(':').unwrap().1.strip_suffix("\"\n}").unwrap();
        let bytes: Vec<u8> =
            (0..64).map(|i| u8::from_str_radix(&sig[2 * i..2 * i + 2], 16).unwrap()).collect();
        let sig = Signature::from_slice(&bytes).unwrap();
        let check = |body: &str| {
            key.verifying_key().verify(format!("{CONTEXT}{body}\n}}").as_bytes(), &sig).is_ok()
        };
        assert!(check(body));
        assert!(!check(&body.replace("2.5", "9.5")));
    }

    /// The website scores reports itself; its copy of the reference table
    /// must match, and so must the version in its header.
    #[test]
    fn website_reference_table_matches() {
        let v: serde_json::Value =
            serde_json::from_str(include_str!("../web/src/reference.json")).unwrap();
        assert_eq!(v["workload_version"], crate::score::WORKLOAD_VERSION);
        let page = include_str!("../web/public/index.html");
        assert!(page.contains(&format!("workload v{}<", crate::score::WORKLOAD_VERSION)));
        let tests = v["tests"].as_object().unwrap();
        assert_eq!(tests.len(), crate::score::REFERENCE.len());
        for (id, reference) in crate::score::REFERENCE {
            assert_eq!(tests[*id].as_f64(), Some(*reference), "{id}");
        }
        // The server pins each test's work (web/src/verify.js), so every test
        // needs a positive expected-work entry alongside its reference.
        let work = v["work"].as_object().unwrap();
        assert_eq!(work.len(), crate::score::REFERENCE.len());
        for (id, _) in crate::score::REFERENCE {
            assert!(work[*id].as_f64().is_some_and(|w| w > 0.0), "work for {id}");
        }
    }
}
