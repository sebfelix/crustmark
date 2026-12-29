use crustmark::{SglangRelease, VllmRelease};
use serde_json::Value;
use std::path::Path;

// The reference runners and the inventory must agree on which releases have
// their own Gumbel files. Compatibility ranges alone cannot tell us this.
pub const VLLM_RELEASES: &[VllmRelease] = &[
    VllmRelease::V0_30_0,
    VllmRelease::V0_31_0,
    VllmRelease::V0_32_0,
    VllmRelease::V0_33_0,
    VllmRelease::V0_34_0,
    VllmRelease::V0_35_0,
    VllmRelease::V0_36_0,
];
pub const SGLANG_RELEASES: &[SglangRelease] = &[
    SglangRelease::V0_5_22,
    SglangRelease::V0_5_23,
    SglangRelease::V1_0_0,
    SglangRelease::V1_0_1,
];

pub fn root() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures"))
}

pub fn read_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap_or_else(|err| panic!("{}: {err}", path.display()));
    serde_json::from_slice(&bytes).unwrap_or_else(|err| panic!("{}: {err}", path.display()))
}
