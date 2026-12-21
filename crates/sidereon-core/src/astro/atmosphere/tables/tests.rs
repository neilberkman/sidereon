use super::{PAVGM, PD, PDL, PDM, PMA, PS, PT, PTL, PTM, SAM};

fn parse_hex_bits(word: &str) -> u64 {
    u64::from_str_radix(word.trim_start_matches("0x"), 16).expect("valid 64-bit hex word")
}

fn check_1d<'a>(rows: &mut impl Iterator<Item = &'a str>, name: &str, values: &[f64]) {
    for (i, &val) in values.iter().enumerate() {
        let line = rows
            .next()
            .unwrap_or_else(|| panic!("missing row for {name}[{i}]"));
        let fields: Vec<_> = line.split_whitespace().collect();
        assert_eq!(fields.len(), 3, "expected 3 fields for {name}[{i}]");
        assert_eq!(fields[0], name);
        assert_eq!(fields[1].parse::<usize>().unwrap(), i);
        assert_eq!(
            val.to_bits(),
            parse_hex_bits(fields[2]),
            "{name}[{i}] bit mismatch"
        );
    }
}

fn check_2d<'a>(rows: &mut impl Iterator<Item = &'a str>, name: &str, rows_2d: &[&[f64]]) {
    for (col, slice) in rows_2d.iter().enumerate() {
        for (row, &val) in slice.iter().enumerate() {
            let line = rows
                .next()
                .unwrap_or_else(|| panic!("missing row for {name}[{col}][{row}]"));
            let fields: Vec<_> = line.split_whitespace().collect();
            assert_eq!(
                fields.len(),
                4,
                "expected 4 fields for {name}[{col}][{row}]"
            );
            assert_eq!(fields[0], name);
            assert_eq!(fields[1].parse::<usize>().unwrap(), col);
            assert_eq!(fields[2].parse::<usize>().unwrap(), row);
            assert_eq!(
                val.to_bits(),
                parse_hex_bits(fields[3]),
                "{name}[{col}][{row}] bit mismatch"
            );
        }
    }
}

#[test]
fn tables_match_fortran_block_data_bits() {
    let fixture =
        include_str!("../../../../tests/fixtures/astrodynamics/nrlmsise00_coefficients.bits");
    let mut rows = fixture
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'));

    check_1d(&mut rows, "pt", &PT);
    check_2d(&mut rows, "pd", &PD.each_ref().map(|r| r.as_slice()));
    check_1d(&mut rows, "ps", &PS);
    check_2d(&mut rows, "pdl", &PDL.each_ref().map(|r| r.as_slice()));
    check_1d(&mut rows, "ptm", &PTM);
    check_2d(&mut rows, "pdm", &PDM.each_ref().map(|r| r.as_slice()));
    check_2d(&mut rows, "ptl", &PTL.each_ref().map(|r| r.as_slice()));
    check_2d(&mut rows, "pma", &PMA.each_ref().map(|r| r.as_slice()));
    check_1d(&mut rows, "sam", &SAM);
    check_1d(&mut rows, "pavgm", &PAVGM);

    assert!(
        rows.next().is_none(),
        "unexpected trailing rows in nrlmsise00_coefficients.bits"
    );
}
