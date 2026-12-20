//! Timing loop and binary64 output lines shared by the Rust harnesses.

use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

/// Runs `warmup` untimed calls, then `repetitions` timed calls, and prints
/// one line of nanoseconds per timed call. Returns the last result.
pub fn series<T>(warmup: usize, repetitions: usize, mut call: impl FnMut(usize) -> T) -> T {
    let mut result = None;
    for index in 0..warmup {
        result = Some(black_box(call(index)));
    }
    let mut times = Vec::with_capacity(repetitions);
    for repetition in 0..repetitions {
        let start = Instant::now();
        result = Some(black_box(call(warmup + repetition)));
        times.push(start.elapsed().as_nanos());
    }
    let mut out = String::new();
    for time in times {
        writeln!(out, "{time}").unwrap();
    }
    print!("{out}");
    result.expect("at least one call")
}

/// Output lines `<field> <hex bits>...`; path "-" keeps only a checksum.
pub struct Lines {
    out: Option<String>,
    checksum: u64,
}

impl Lines {
    pub fn new(path: &str) -> Self {
        Self {
            out: (path != "-").then(String::new),
            checksum: 0,
        }
    }

    pub fn add(&mut self, field: &str, values: &[f64]) -> &mut Self {
        match &mut self.out {
            None => {
                for value in values {
                    self.checksum = self.checksum.wrapping_mul(31).wrapping_add(value.to_bits());
                }
            }
            Some(out) => {
                out.push_str(field);
                for value in values {
                    write!(out, " {:x}", value.to_bits()).unwrap();
                }
                out.push('\n');
            }
        }
        self
    }

    pub fn write(&self, path: &str) {
        match &self.out {
            None => eprintln!("checksum {:x}", self.checksum),
            Some(out) => std::fs::write(path, out).expect("write outputs"),
        }
    }
}

/// Parse a binary64 written as its hexadecimal bit pattern.
pub fn hex(value: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(value, 16).expect("hex bits"))
}

/// Parse a command-line argument.
pub fn arg<T: std::str::FromStr>(args: &[String], index: usize) -> T
where
    T::Err: std::fmt::Debug,
{
    args[index].parse().expect("argument")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_decodes_exact_binary64_bit_patterns() {
        assert_eq!(hex("3ff0000000000000").to_bits(), 1.0_f64.to_bits());
        assert_eq!(hex("8000000000000000").to_bits(), (-0.0_f64).to_bits());
        assert_eq!(
            hex("c00921fb54442d18").to_bits(),
            (-std::f64::consts::PI).to_bits()
        );
    }

    #[test]
    fn lines_writes_hex_rows_and_checksum_mode() {
        let path = std::env::temp_dir().join(format!(
            "sidereon-harness-test-{}-{}.txt",
            std::process::id(),
            line!()
        ));
        let path_str = path.to_str().expect("utf-8 temp path");

        let mut out = Lines::new(path_str);
        out.add("pos", &[1.0, -0.0]).add("vel", &[-2.5]);
        out.write(path_str);

        let written = std::fs::read_to_string(&path).expect("read written output");
        std::fs::remove_file(&path).expect("remove temp output");
        assert_eq!(
            written,
            "pos 3ff0000000000000 8000000000000000\nvel c004000000000000\n"
        );

        let mut sink = Lines::new("-");
        sink.add("pos", &[1.0, -0.0]);
        assert!(sink.out.is_none());
        assert_ne!(sink.checksum, 0);
    }

    #[test]
    fn series_runs_warmup_and_repetitions_in_order() {
        let mut seen = Vec::new();
        let last = series(2, 3, |index| {
            seen.push(index);
            index * 10
        });
        assert_eq!(seen, vec![0, 1, 2, 3, 4]);
        assert_eq!(last, 40);
    }

    #[test]
    fn arg_parses_typed_cli_values() {
        let args = vec!["bin".to_string(), "42".to_string()];
        let parsed: usize = arg(&args, 1);
        assert_eq!(parsed, 42);
    }
}
