use sha2::{Digest, Sha256};

pub(crate) const DUAL_KEY_GUMBEL_DOMAIN_A: &[u8] = b"key_a";
pub(crate) const DUAL_KEY_GUMBEL_DOMAIN_B: &[u8] = b"key_b";
pub(crate) const SYNTHID_TEXT_DOMAIN: &[u8] = b"synthid_text";

/// Match vLLM's derive_watermark_key: SHA-256(domain || key_be), first 8 bytes.
pub(crate) fn derive_domain_key(domain: &[u8], key: u64) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(domain);
    hasher.update(key.to_be_bytes());
    let digest = hasher.finalize();
    u64::from_be_bytes(digest[..8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_key_gumbel_domain_keys() {
        assert_eq!(
            derive_domain_key(DUAL_KEY_GUMBEL_DOMAIN_A, 42),
            37_150_756_557_148_556
        );
        assert_eq!(
            derive_domain_key(DUAL_KEY_GUMBEL_DOMAIN_B, 42),
            15_826_636_237_805_488_045
        );
    }

    #[test]
    fn synthid_text_domain_key() {
        assert_eq!(
            derive_domain_key(SYNTHID_TEXT_DOMAIN, 42),
            4_210_211_385_778_292_129
        );
    }
}
