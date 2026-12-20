//! Shared binary64 hex and TLE helpers for the Sidereon workflow binaries.

use std::collections::BTreeMap;
use std::path::Path;

pub fn f64_to_hex(value: f64) -> String {
    format!("{:016x}", value.to_bits())
}

pub fn hex_to_f64(word: &str) -> Result<f64, String> {
    let stripped = word
        .strip_prefix("0x")
        .or_else(|| word.strip_prefix("0X"))
        .unwrap_or(word);
    if stripped.len() != 16 {
        return Err(format!("expected 16 hex digits, got {word:?}"));
    }
    u64::from_str_radix(stripped, 16)
        .map(f64::from_bits)
        .map_err(|err| format!("invalid hex binary64 {word:?}: {err}"))
}

pub fn parse_tle_catalog(
    path: &Path,
) -> Result<BTreeMap<String, (String, String, String)>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let lines: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if !lines.len().is_multiple_of(3) {
        return Err(format!(
            "TLE line count {} is not a multiple of 3",
            lines.len()
        ));
    }
    let mut catalog = BTreeMap::new();
    for chunk in lines.as_chunks::<3>().0 {
        let name = chunk[0].to_string();
        let line1 = chunk[1].to_string();
        let line2 = chunk[2].to_string();
        let norad = line1
            .get(2..7)
            .ok_or_else(|| format!("short TLE line 1: {line1}"))?
            .trim()
            .to_string();
        catalog.insert(norad, (name, line1, line2));
    }
    Ok(catalog)
}
