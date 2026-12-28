/// Exact upstream version, independent of provider support and verification.
///
/// A release candidate precedes the stable release with the same major,
/// minor and patch numbers. Providers opt into individual candidates explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Version {
    /// Major version number.
    pub major: u32,
    /// Minor version number.
    pub minor: u32,
    /// Patch version number, preserved even for unverified patches.
    pub patch: u32,
    /// Release candidate number, or `None` for a stable release.
    pub rc: Option<u32>,
}

impl Version {
    /// Creates a stable version with the given major, minor and patch numbers.
    ///
    /// ```
    /// use crustmark::Version;
    ///
    /// const RELEASE: Version = Version::new(5, 27, 1);
    /// assert_eq!((RELEASE.major, RELEASE.minor, RELEASE.patch), (5, 27, 1));
    /// assert_eq!(RELEASE.rc, None);
    /// ```
    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
            rc: None,
        }
    }

    /// Creates a numbered release candidate for the given version.
    ///
    /// ```
    /// use crustmark::Version;
    ///
    /// const CANDIDATE: Version = Version::rc(1, 4, 0, 7);
    /// assert_eq!(CANDIDATE.rc, Some(7));
    /// assert_ne!(CANDIDATE, Version::new(1, 4, 0));
    /// ```
    pub const fn rc(major: u32, minor: u32, patch: u32, rc: u32) -> Self {
        Self {
            rc: Some(rc),
            ..Self::new(major, minor, patch)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Version;

    #[test]
    fn candidate_preserves_the_full_patch_version() {
        let candidate = Version::rc(1, 2, 3, 4);
        assert_eq!(
            candidate,
            Version {
                major: 1,
                minor: 2,
                patch: 3,
                rc: Some(4)
            }
        );
    }

    #[test]
    fn candidate_zero_is_distinct_from_a_stable_release() {
        let candidate = Version::rc(1, 4, 0, 0);
        assert_eq!(candidate.rc, Some(0));
        assert_ne!(candidate, Version::new(1, 4, 0));
    }
}
