const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_C1: u64 = 0xBF58_476D_1CE4_E5B9;
const MIX_C2: u64 = 0x94D0_49BB_1331_11EB;
const SECONDARY_SALT: u64 = 0xD1B5_4A32_D192_ED03;

use super::philox::philox4x32_10;

fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(MIX_C1);
    x ^= x >> 27;
    x = x.wrapping_mul(MIX_C2);
    x ^ (x >> 31)
}

pub(crate) fn context_seed(key: u64, context: &[u32]) -> u64 {
    context.iter().fold(key, |acc, &token_id| {
        mix64((acc ^ u64::from(token_id)).wrapping_add(GOLDEN))
    })
}

pub(crate) fn philox_uniform(seed: u64, token_id: u32) -> f32 {
    let counter = [token_id, 0, 0, 0];
    let key = [seed as u32, (seed >> 32) as u32];
    let philox_word = philox4x32_10(counter, key)[0];
    let numerator = 2 * (philox_word >> 9) + 1;
    numerator as f32 / (1_u32 << 24) as f32
}

pub(crate) fn secondary_key(key: u64) -> u64 {
    mix64(key ^ SECONDARY_SALT)
}

#[cfg(test)]
mod tests {
    use super::{context_seed, mix64, philox_uniform, secondary_key};

    fn references() -> Vec<serde_json::Value> {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/tokens/tensorrt_llm/1.4.0rc7/philox.json"
        ))
        .unwrap();
        let cases = fixture["references"].as_array().unwrap();
        assert_eq!(cases.len(), 7);
        cases.clone()
    }

    #[test]
    fn context_seeds_match_tensorrt_llm() {
        for case in references() {
            let input = &case["in"];
            let output = &case["out"];
            let context: Vec<u32> = serde_json::from_value(input["context"].clone()).unwrap();
            for (label, key) in [
                ("primary", &input["key"]),
                ("secondary", &output["secondary_key"]),
            ] {
                assert_eq!(
                    context_seed(key.as_u64().unwrap(), &context),
                    output[label]["context_seed"].as_u64().unwrap(),
                    "{} ({label})",
                    case["name"]
                );
            }
        }
    }

    #[test]
    fn philox_uniform_matches_tensorrt_llm() {
        for case in references() {
            let token_id = u32::try_from(case["in"]["token_id"].as_u64().unwrap()).unwrap();
            for label in ["primary", "secondary"] {
                // Use the reference seed to test the Philox conversion in isolation.
                let expected = &case["out"][label];
                let seed = expected["context_seed"].as_u64().unwrap();
                let uniform = expected["uniform"].as_f64().unwrap() as f32;
                assert_eq!(
                    philox_uniform(seed, token_id).to_bits(),
                    uniform.to_bits(),
                    "{} ({label})",
                    case["name"]
                );
            }
        }
    }

    #[test]
    fn mix64_test() {
        assert_eq!(mix64(0), 0x0000_0000_0000_0000);
        assert_eq!(mix64(1), 0x5692_161D_100B_05E5);
        assert_eq!(mix64(42), 0xA759_EA27_D472_7622);
        assert_eq!(mix64(u64::MAX), 0xB4D0_55FC_F2CB_BD7B);
    }

    #[test]
    fn context_seed_test() {
        assert_eq!(context_seed(42, &[7, 11]), 15_068_200_124_972_702_636);
        assert_eq!(context_seed(0, &[0]), 16_294_208_416_658_607_535);
        assert_eq!(context_seed(42, &[u32::MAX, 8]), 15_083_112_069_255_833_904);
    }

    #[test]
    fn secondary_key_test() {
        for case in references() {
            // Use the reference seed to test the secondary key generation.
            let key = case["in"]["key"].as_u64().unwrap();
            let expected = case["out"]["secondary_key"].as_u64().unwrap();
            assert_eq!(secondary_key(key), expected, "{}", case["name"]);
        }
    }
}
