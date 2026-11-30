use serde_json::Value;

pub fn assert_provenance(document: &Value, revision: &str, generator: &str, sp3: bool) {
    let provenance = &document["provenance"];
    let flags = provenance["compiler_flags"].as_str().unwrap();
    let configuration = if sp3 {
        "-D_DARWIN_C_SOURCE"
    } else {
        "-ffunction-sections -fdata-sections"
    };
    assert_eq!(
        flags,
        format!(
            "-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w -I$RTKLIB_SRC \
             -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 \
             {configuration} -include portable-math/math.h"
        )
    );
    assert_eq!(provenance["libm"], "0.2.16");
    assert_eq!(provenance["revision"], revision);
    assert_eq!(provenance["generator"], generator);
}
