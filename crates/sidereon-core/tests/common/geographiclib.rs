const GEOGRAPHICLIB: &str = include_str!("../fixtures/geodesic/geographiclib.bits");

pub(super) struct ReferenceCase {
    pub name: &'static str,
    pub args: [f64; 4],
    pub expected: Vec<u64>,
}

pub(super) fn reference_cases(kind: &str) -> impl Iterator<Item = ReferenceCase> + '_ {
    GEOGRAPHICLIB.lines().filter_map(move |line| {
        let mut fields = line.split_whitespace();
        if fields.next()? != kind {
            return None;
        }
        let name = fields.next().expect("case name");
        let mut bits = fields.map(|field| u64::from_str_radix(field, 16).expect("binary64 bits"));
        let args = std::array::from_fn(|_| f64::from_bits(bits.next().expect("input bits")));
        Some(ReferenceCase {
            name,
            args,
            expected: bits.collect(),
        })
    })
}
