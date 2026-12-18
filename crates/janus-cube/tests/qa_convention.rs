//! Parity with Zeit: every case of the reference table generated from Zeit 3.13.0 (zeit/_qa.py) must give the same
//! answer under Janus's rule.
use janus_cube::{QaMask, QaRule};

#[test]
fn matches_zeit_qa_convention() {
    let text = include_str!("data/zeit_qa_convention.json");
    let v: serde_json::Value = serde_json::from_str(text).unwrap();
    let masks = v["masks"].as_object().unwrap();
    let mut checked = 0;
    for (product, case) in v["cases"].as_object().unwrap() {
        let rule = match product.as_str() {
            "landsat_c2" => QaRule::LandsatC2,
            "scl" => QaRule::Scl,
            "hls_fmask" => QaRule::HlsFmask,
            "fmask" => QaRule::Fmask,
            other => panic!("unknown product {other}"),
        };
        let codes: Vec<u32> = case["codes"].as_array().unwrap().iter().map(|c| c.as_u64().unwrap() as u32).collect();
        for (name, clear) in case["clear"].as_object().unwrap() {
            let classes: Vec<&str> = masks[name].as_array().unwrap().iter().map(|c| c.as_str().unwrap()).collect();
            let mask = QaMask::from_names(&classes).unwrap();
            let clear = clear.as_array().unwrap();
            assert_eq!(clear.len(), codes.len(), "{product}/{name}");
            for (code, want) in codes.iter().zip(clear) {
                assert_eq!(rule.usable_with(*code, mask), want.as_bool().unwrap(), "{product} mask {name} code {code}");
                checked += 1;
            }
        }
    }
    assert!(checked > 500, "only {checked} cases");
    // the default mask is the table's "default"
    assert_eq!(QaMask::from_names(&["cloud", "shadow", "cirrus", "snow"]).unwrap(), QaMask::DEFAULT);
}
