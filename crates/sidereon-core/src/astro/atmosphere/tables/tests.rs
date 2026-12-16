//! Every element of the ten coefficient definitions in `nrlmsise-00_data.c`
//! (release 20041227), compared by binary64 word with the reference's own
//! storage.

use super::*;

const REFERENCE: &str =
    include_str!("../../../../tests/fixtures/astrodynamics/nrlmsise00_coefficients.bits");

struct Table {
    name: &'static str,
    dimensions: Vec<usize>,
    values: Vec<f64>,
}

fn vector<const N: usize>(name: &'static str, table: &[f64; N]) -> Table {
    Table {
        name,
        dimensions: vec![N],
        values: table.to_vec(),
    }
}

fn matrix<const R: usize, const C: usize>(name: &'static str, table: &[[f64; C]; R]) -> Table {
    Table {
        name,
        dimensions: vec![R, C],
        values: table.iter().flatten().copied().collect(),
    }
}

/// `PT`, `PD`, `PS`, `PDL`, `PTM`, `PDM`, `PTL`, `PMA`, `SAM` and `PAVGM`
/// under their names in the reference.
fn tables() -> Vec<Table> {
    vec![
        vector("pt", &PT),
        matrix("pd", &PD),
        vector("ps", &PS),
        matrix("pdl", &PDL),
        vector("ptm", &PTM),
        matrix("pdm", &PDM),
        matrix("ptl", &PTL),
        matrix("pma", &PMA),
        vector("sam", &SAM),
        vector("pavgm", &PAVGM),
    ]
}

/// Row-major indices of storage element `flat`.
fn position(mut flat: usize, dimensions: &[usize]) -> Vec<usize> {
    let mut index = vec![0; dimensions.len()];
    for (slot, extent) in index.iter_mut().zip(dimensions).rev() {
        *slot = flat % extent;
        flat /= extent;
    }
    index
}

/// Checks `reference` against `tables`: exactly the same table names, each
/// once, the same dimensions, every element in row-major order with its
/// indices and binary64 word, then the element count and nothing after it.
fn compare(reference: &str, tables: &[Table]) -> Result<(), String> {
    let mut lines = reference.lines().skip_while(|line| line.starts_with('#'));
    let mut seen = Vec::new();
    let mut elements = 0_usize;
    let mut differences = Vec::new();
    loop {
        let line = lines
            .next()
            .ok_or("reference ends without its element count")?;
        let fields: Vec<_> = line.split_whitespace().collect();
        match fields.as_slice() {
            ["end", count] => {
                if count.parse::<usize>() != Ok(elements) {
                    return Err(format!("element count {count}, read {elements}"));
                }
                break;
            }
            ["table", name, extents @ ..] => {
                if seen.contains(name) {
                    return Err(format!("{name} appears twice"));
                }
                seen.push(*name);
                let table = tables
                    .iter()
                    .find(|table| table.name == *name)
                    .ok_or_else(|| format!("unexpected table {name}"))?;
                let dimensions = extents
                    .iter()
                    .map(|extent| extent.parse::<usize>())
                    .collect::<Result<Vec<usize>, _>>()
                    .map_err(|_| format!("{name}: invalid dimensions {extents:?}"))?;
                if dimensions != table.dimensions {
                    return Err(format!(
                        "{name}: reference dimensions {dimensions:?}, table {:?}",
                        table.dimensions
                    ));
                }
                assert_eq!(table.values.len(), dimensions.iter().product::<usize>());
                for (flat, value) in table.values.iter().enumerate() {
                    let index = position(flat, &dimensions);
                    let label = index
                        .iter()
                        .fold((*name).to_owned(), |label, i| format!("{label}[{i}]"));
                    let line = lines
                        .next()
                        .ok_or_else(|| format!("reference ends before {label}"))?;
                    let fields: Vec<_> = line.split_whitespace().collect();
                    let expected: Vec<_> = index.iter().map(ToString::to_string).collect();
                    let word = match fields.split_last() {
                        Some((word, [record, indices @ ..]))
                            if record == name && indices == expected.as_slice() =>
                        {
                            word
                        }
                        _ => return Err(format!("expected {label}, found {line:?}")),
                    };
                    let bits = Some(word)
                        .filter(|word| {
                            word.len() == 16 && word.bytes().all(|b| b.is_ascii_hexdigit())
                        })
                        .and_then(|word| u64::from_str_radix(word, 16).ok())
                        .ok_or_else(|| format!("{label}: invalid word {word:?}"))?;
                    if bits != value.to_bits() {
                        differences.push(format!(
                            "{label}: reference {bits:016x}, table {:016x}",
                            value.to_bits()
                        ));
                    }
                    elements += 1;
                }
            }
            _ => return Err(format!("unexpected record {line:?}")),
        }
    }
    if let Some(line) = lines.next() {
        return Err(format!("data after the element count: {line:?}"));
    }
    let missing: Vec<_> = tables
        .iter()
        .map(|table| table.name)
        .filter(|name| !seen.contains(name))
        .collect();
    if !missing.is_empty() {
        return Err(format!("missing tables {missing:?}"));
    }
    if differences.is_empty() {
        Ok(())
    } else {
        Err(differences.join("\n"))
    }
}

#[test]
fn coefficients_match_reference_definitions() {
    compare(REFERENCE, &tables()).unwrap_or_else(|error| panic!("{error}"));
}

#[test]
fn flipped_unused_sam_bit_is_detected() {
    let mut tables = tables();
    let sam = tables.iter_mut().find(|table| table.name == "sam").unwrap();
    assert_eq!(sam.values[73].to_bits(), 0);
    sam.values[73] = f64::from_bits(1);
    assert_eq!(
        compare(REFERENCE, &tables),
        Err("sam[73]: reference 0000000000000000, table 0000000000000001".to_owned())
    );
}

#[test]
fn malformed_reference_is_rejected() {
    let (body, end) = REFERENCE.trim_end().rsplit_once('\n').unwrap();
    assert_eq!(end, "end 3340");
    let pavgm = body.find("table pavgm").unwrap();
    let without_last = body.rsplit_once('\n').unwrap().0;
    let cases = [
        (
            REFERENCE[..REFERENCE.find("sam 51 ").unwrap()].to_owned(),
            "reference ends before sam[51]",
        ),
        (
            format!("{without_last}\n{end}\n"),
            "expected pavgm[9], found \"end 3340\"",
        ),
        (
            format!("{body}\n"),
            "reference ends without its element count",
        ),
        (
            format!("{body}\n{}\n{end}\n", &body[pavgm..]),
            "pavgm appears twice",
        ),
        (
            format!("{REFERENCE}pavgm 0 0000000000000000\n"),
            "data after the element count",
        ),
        (
            format!("{}end 3330\n", &body[..pavgm]),
            "missing tables [\"pavgm\"]",
        ),
        (
            REFERENCE.replace("table pavgm", "table extra"),
            "unexpected table extra",
        ),
        (
            REFERENCE.replace("table sam 100", "table sam 99"),
            "sam: reference dimensions [99], table [100]",
        ),
        (
            REFERENCE.replace("\nend 3340", "\nend 3339"),
            "element count 3339, read 3340",
        ),
    ];
    for (reference, error) in cases {
        let result = compare(&reference, &tables());
        assert!(
            matches!(&result, Err(message) if message.contains(error)),
            "{error}: {result:?}"
        );
    }
}
