use std::cmp::Ordering;
use std::fmt;
use std::ops::Range;
use std::str::FromStr;

/// Exact upstream version, independent of provider support and verification.
///
/// Versions sort by major, minor and patch number, then by candidate number.
/// All candidates precede the corresponding stable release. A version range
/// can therefore include candidates that a provider has not opted into.
///
/// ```
/// use crustmark::Version;
///
/// assert!(Version::rc(1, 4, 0, 7) < Version::rc(1, 4, 0, 10));
/// assert!(Version::rc(1, 4, 0, 10) < Version::new(1, 4, 0));
/// assert!(Version::new(1, 4, 0) < Version::rc(1, 4, 1, 0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

/// Failure to parse a [`Version`] from text.
///
/// Provider support is checked separately when resolving a profile.
///
/// ```
/// use crustmark::VersionParseError;
///
/// let error: &dyn std::error::Error = &VersionParseError::InvalidFormat;
/// assert!(error.to_string().contains("major.minor.patch"));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum VersionParseError {
    /// The version has too few or too many dot-separated components.
    #[error("Expected a version in the format major.minor.patch or major.minor.patchrcN.")]
    InvalidFormat,
    /// A major, minor or patch component is invalid or exceeds [`u32::MAX`].
    #[error("Expected each version component to be an unsigned 32-bit decimal integer.")]
    InvalidNumber,
    /// The number after `rc` is missing, invalid or exceeds [`u32::MAX`].
    #[error("Expected an unsigned 32-bit decimal integer after 'rc'.")]
    InvalidReleaseCandidate,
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

    /// Returns whether this stable release falls in `start..end` (exclusive end).
    ///
    /// Providers must opt into candidates explicitly, even when they sort
    /// inside the range, as `5.28.0rc1` does in `5.23.0..5.28.0`.
    pub(super) fn in_stable_range(&self, range: Range<Self>) -> bool {
        self.rc.is_none() && range.contains(self)
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Self) -> Ordering {
        let current = (self.major, self.minor, self.patch);
        let other_version = (other.major, other.minor, other.patch);
        current.cmp(&other_version).then_with(|| {
            // Option sorts None first, but the stable release follows every candidate.
            match (self.rc, other.rc) {
                (None, None) => Ordering::Equal,
                (Some(a), Some(b)) => a.cmp(&b),
                (None, Some(_)) => Ordering::Greater,
                (Some(_), None) => Ordering::Less,
            }
        })
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Formats stable versions as `5.27.1` and release candidates as `1.4.0rc7`.
impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        if let Some(rc) = self.rc {
            write!(f, "rc{rc}")?;
        }
        Ok(())
    }
}

/// Parses three dot-separated decimal numbers with an optional `rcN` suffix.
/// Each number must fit in a `u32`. Signs and whitespace are rejected.
/// Provider support is checked separately.
///
/// ```
/// use crustmark::{Version, VersionParseError};
///
/// assert_eq!("5.27.1".parse(), Ok(Version::new(5, 27, 1)));
/// assert_eq!("1.4.0rc7".parse(), Ok(Version::rc(1, 4, 0, 7)));
/// assert_eq!("1.4".parse::<Version>(), Err(VersionParseError::InvalidFormat));
/// assert_eq!("1.4.0rc".parse::<Version>(), Err(VersionParseError::InvalidReleaseCandidate));
/// ```
impl FromStr for Version {
    type Err = VersionParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let parse_u32 = |s: &str| {
            // Rust's unsigned integer parser also accepts a leading plus sign.
            if s.starts_with('+') {
                return Err(VersionParseError::InvalidNumber);
            }
            s.parse::<u32>()
                .map_err(|_| VersionParseError::InvalidNumber)
        };

        let mut parts = s.split('.');
        let major = parts.next().ok_or(VersionParseError::InvalidFormat)?;
        let minor = parts.next().ok_or(VersionParseError::InvalidFormat)?;
        let patch = parts.next().ok_or(VersionParseError::InvalidFormat)?;
        if parts.next().is_some() {
            return Err(VersionParseError::InvalidFormat);
        }

        let major = parse_u32(major)?;
        let minor = parse_u32(minor)?;
        match patch.split_once("rc") {
            Some((patch, rc)) => {
                let patch = parse_u32(patch)?;
                let rc = parse_u32(rc).map_err(|_| VersionParseError::InvalidReleaseCandidate)?;
                Ok(Self::rc(major, minor, patch, rc))
            }
            None => {
                let patch = parse_u32(patch)?;
                Ok(Self::new(major, minor, patch))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Version, VersionParseError};
    use std::fmt::{self, Write};

    #[test]
    fn stable_versions_round_trip_through_display() {
        for version in [
            Version::new(0, 0, 0),
            Version::new(5, 27, 1),
            Version::new(u32::MAX, u32::MAX, u32::MAX),
        ] {
            assert_eq!(version.to_string().parse(), Ok(version));
        }
    }

    #[test]
    fn release_candidates_round_trip_through_display() {
        for (text, version) in [
            ("1.4.0rc0", Version::rc(1, 4, 0, 0)),
            ("1.4.0rc7", Version::rc(1, 4, 0, 7)),
            ("1.4.12rc34", Version::rc(1, 4, 12, 34)),
            ("1.4.0rc4294967295", Version::rc(1, 4, 0, u32::MAX)),
        ] {
            assert_eq!(text.parse(), Ok(version));
            assert_eq!(version.to_string(), text);
        }
    }

    #[test]
    fn parsing_rejects_invalid_candidate_numbers() {
        for input in [
            "1.4.0rc",
            "1.4.0rc+1",
            "1.4.0rc-1",
            "1.4.0rc 1",
            "1.4.0rc1rc2",
            "1.4.0rc4294967296",
        ] {
            assert_eq!(
                input.parse::<Version>(),
                Err(VersionParseError::InvalidReleaseCandidate),
                "{input:?}"
            );
        }
    }

    #[test]
    fn parsing_checks_the_patch_before_the_candidate_number() {
        for input in ["1.4.xrc7", "1.4.rc7", "1.4.4294967296rc7", "1.4.xrc"] {
            assert_eq!(
                input.parse::<Version>(),
                Err(VersionParseError::InvalidNumber),
                "{input:?}"
            );
        }
    }

    #[test]
    fn parsing_checks_component_count_before_numbers() {
        for input in ["", "1", "1.4", "1.4.0.", "1.4.0.1", "1.x.0.1"] {
            assert_eq!(
                input.parse::<Version>(),
                Err(VersionParseError::InvalidFormat),
                "{input:?}"
            );
        }
    }

    #[test]
    fn parsing_rejects_empty_signed_invalid_and_overflowing_numbers() {
        for input in [
            ".2.3",
            "1..3",
            "1.2.",
            "v1.2.3",
            "1.x.0",
            "1.2.3-beta",
            "+1.2.3",
            "1.+2.3",
            "1.2.+3",
            "1.-2.3",
            " 1.2.3",
            "1.2.3 ",
            "4294967296.0.0",
            "1.4294967296.0",
            "1.2.4294967296",
        ] {
            assert_eq!(
                input.parse::<Version>(),
                Err(VersionParseError::InvalidNumber),
                "{input:?}"
            );
        }
    }

    #[test]
    fn display_preserves_all_three_version_components() {
        assert_eq!(Version::new(0, 36, 0).to_string(), "0.36.0");
        assert_eq!(Version::new(5, 27, 1).to_string(), "5.27.1");
    }

    #[test]
    fn display_appends_the_candidate_number_without_a_separator() {
        assert_eq!(Version::rc(1, 4, 0, 0).to_string(), "1.4.0rc0");
        assert_eq!(Version::rc(1, 4, 0, 12).to_string(), "1.4.0rc12");
    }

    #[test]
    fn display_propagates_write_errors_in_both_parts() {
        struct LimitedWriter(usize);

        impl Write for LimitedWriter {
            fn write_str(&mut self, text: &str) -> fmt::Result {
                self.0 = self.0.checked_sub(text.len()).ok_or(fmt::Error)?;
                Ok(())
            }
        }

        let stable = Version::new(1, 4, 0);
        let candidate = Version::rc(1, 4, 0, 7);
        assert!(write!(LimitedWriter(0), "{stable}").is_err());
        assert!(write!(LimitedWriter("1.4.0".len()), "{candidate}").is_err());
    }

    #[test]
    fn comparisons_follow_release_order_across_all_pairs() {
        let releases = [
            Version::new(1, 3, 9),
            Version::rc(1, 4, 0, 0),
            Version::rc(1, 4, 0, 1),
            Version::rc(1, 4, 0, 7),
            Version::rc(1, 4, 0, 10),
            Version::rc(1, 4, 0, u32::MAX),
            Version::new(1, 4, 0),
            Version::rc(1, 4, 1, 1),
            Version::new(1, 4, 1),
            Version::new(2, 0, 0),
        ];

        // Check every pair against its position, including nonadjacent releases
        // to cover transitivity and both directions of each comparison.
        for (i, a) in releases.iter().enumerate() {
            for (j, b) in releases.iter().enumerate() {
                let expected = i.cmp(&j);
                assert_eq!(a.cmp(b), expected, "{a:?} vs {b:?}");
                assert_eq!(a.partial_cmp(b), Some(expected), "{a:?} vs {b:?}");
                assert_eq!(a == b, expected.is_eq(), "{a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn half_open_range_includes_candidates_of_the_upper_bound() {
        let range = Version::new(5, 23, 0)..Version::new(5, 28, 0);
        assert!(!range.contains(&Version::rc(5, 23, 0, 1)));
        assert!(range.contains(&Version::new(5, 23, 0)));
        assert!(range.contains(&Version::new(5, 27, u32::MAX)));
        assert!(range.contains(&Version::rc(5, 28, 0, 1)));
        assert!(!range.contains(&Version::new(5, 28, 0)));
    }

    #[test]
    fn stable_range_includes_the_start_and_all_patches_before_the_end() {
        let range = Version::new(1, 0, 1)..Version::new(1, 1, 0);
        assert!(!Version::new(1, 0, 0).in_stable_range(range.clone()));
        assert!(Version::new(1, 0, 1).in_stable_range(range.clone()));
        assert!(Version::new(1, 0, u32::MAX).in_stable_range(range.clone()));
        assert!(!Version::new(1, 1, 0).in_stable_range(range));
    }

    #[test]
    fn stable_range_rejects_candidates_that_sort_inside_the_range() {
        let range = Version::new(5, 23, 0)..Version::new(5, 28, 0);
        for candidate in [
            Version::rc(5, 23, 1, 0),
            Version::rc(5, 27, 0, 7),
            Version::rc(5, 28, 0, u32::MAX),
        ] {
            assert!(range.contains(&candidate));
            assert!(!candidate.in_stable_range(range.clone()), "{candidate}");
        }
    }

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
