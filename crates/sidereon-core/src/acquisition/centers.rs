//! Centers that contribute nothing to a combined product.

use super::AcquisitionFailureKind;

/// What a fetch over several centers does when one center fails.
///
/// A center whose product is not there never stops the fetch. This policy is
/// about failures only; see [`CenterAbsenceReason::is_failure`]. A failure of the
/// caller's own cache is not one of a center and ends the fetch with either
/// value; see [`AcquisitionFailureKind::is_own_host`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum CenterFailurePolicy {
    /// The first failure ends the whole fetch with its error.
    #[default]
    Stop,
    /// The failed center is recorded with its reason and the others go on.
    Record,
}

/// Why one center contributes nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CenterAbsenceReason {
    /// The catalog names no candidate for the center and date.
    NoCandidate,
    /// The center has no cataloged naming convention for the date.
    CatalogUnavailable,
    /// The cache does not hold the product and network access was not allowed.
    OfflineCacheMiss,
    /// The archive does not have the product.
    ProductNotPublished,
    /// The bytes do not have the expected checksum.
    ChecksumMismatch,
    /// The archive answered with an HTTP error status.
    HttpStatus,
    /// Any other failure. A report states its detail as text.
    Unclassified,
    /// The archive asked for a login and no credentials were stated.
    AuthenticationRequired,
    /// The login was refused, or its credentials could not be read.
    AuthenticationFailed,
    /// The archive answered with HTTP status 403.
    AuthorizationDenied,
    /// The archive has withdrawn the product or its location.
    RetiredEndpoint,
    /// A redirect of the archive was refused.
    RedirectPolicyFailure,
    /// The address of the product cannot be requested.
    MalformedUrl,
    /// No usable answer: timeout, failed connection or a refusal of an FTP server.
    Transport,
    /// The HTTP client of the caller failed or gave no valid answer.
    HttpClient,
    /// The content type is that of a web page and not of a product.
    InvalidContentType,
    /// The body is an error page and not a product.
    ErrorDocument,
    /// The body does not have the length that the header states.
    ContentLengthMismatch,
    /// The archive or the product is larger than the limit of the caller.
    DownloadSizeExceeded,
    /// The archive cannot be decompressed.
    Decompression,
    /// The content is not the requested product.
    ProductValidation,
    /// The catalog has no location for the product at the listed sources.
    UnsupportedDistribution,
}

impl CenterAbsenceReason {
    /// Every reason.
    pub const ALL: &'static [Self] = &[
        Self::NoCandidate,
        Self::CatalogUnavailable,
        Self::OfflineCacheMiss,
        Self::ProductNotPublished,
        Self::ChecksumMismatch,
        Self::HttpStatus,
        Self::Unclassified,
        Self::AuthenticationRequired,
        Self::AuthenticationFailed,
        Self::AuthorizationDenied,
        Self::RetiredEndpoint,
        Self::RedirectPolicyFailure,
        Self::MalformedUrl,
        Self::Transport,
        Self::HttpClient,
        Self::InvalidContentType,
        Self::ErrorDocument,
        Self::ContentLengthMismatch,
        Self::DownloadSizeExceeded,
        Self::Decompression,
        Self::ProductValidation,
        Self::UnsupportedDistribution,
    ];

    /// The reason for a center whose product could not be fetched.
    ///
    /// `None` for a failure of the caller's own host
    /// ([`AcquisitionFailureKind::is_own_host`]), which is never recorded as the
    /// absence of a center.
    #[must_use]
    pub const fn from_failure(kind: AcquisitionFailureKind) -> Option<Self> {
        use AcquisitionFailureKind as Kind;
        Some(match kind {
            Kind::OfflineCacheMiss => Self::OfflineCacheMiss,
            Kind::ProductNotPublished => Self::ProductNotPublished,
            Kind::ChecksumMismatch => Self::ChecksumMismatch,
            Kind::HttpStatus => Self::HttpStatus,
            Kind::Unclassified => Self::Unclassified,
            Kind::AuthenticationRequired => Self::AuthenticationRequired,
            Kind::AuthenticationFailed => Self::AuthenticationFailed,
            Kind::AuthorizationDenied => Self::AuthorizationDenied,
            Kind::RetiredEndpoint => Self::RetiredEndpoint,
            Kind::RedirectPolicyFailure => Self::RedirectPolicyFailure,
            Kind::MalformedUrl => Self::MalformedUrl,
            Kind::Transport => Self::Transport,
            Kind::HttpClient => Self::HttpClient,
            Kind::InvalidContentType => Self::InvalidContentType,
            Kind::ErrorDocument => Self::ErrorDocument,
            Kind::ContentLengthMismatch => Self::ContentLengthMismatch,
            Kind::DownloadSizeExceeded => Self::DownloadSizeExceeded,
            Kind::Decompression => Self::Decompression,
            Kind::ProductValidation => Self::ProductValidation,
            Kind::UnsupportedDistribution => Self::UnsupportedDistribution,
            Kind::CacheRead | Kind::CacheWrite => return None,
        })
    }

    /// The failure that this reason names, or `None` if no candidate was tried.
    #[must_use]
    pub const fn failure(self) -> Option<AcquisitionFailureKind> {
        use AcquisitionFailureKind as Kind;
        Some(match self {
            Self::NoCandidate | Self::CatalogUnavailable => return None,
            Self::OfflineCacheMiss => Kind::OfflineCacheMiss,
            Self::ProductNotPublished => Kind::ProductNotPublished,
            Self::ChecksumMismatch => Kind::ChecksumMismatch,
            Self::HttpStatus => Kind::HttpStatus,
            Self::Unclassified => Kind::Unclassified,
            Self::AuthenticationRequired => Kind::AuthenticationRequired,
            Self::AuthenticationFailed => Kind::AuthenticationFailed,
            Self::AuthorizationDenied => Kind::AuthorizationDenied,
            Self::RetiredEndpoint => Kind::RetiredEndpoint,
            Self::RedirectPolicyFailure => Kind::RedirectPolicyFailure,
            Self::MalformedUrl => Kind::MalformedUrl,
            Self::Transport => Kind::Transport,
            Self::HttpClient => Kind::HttpClient,
            Self::InvalidContentType => Kind::InvalidContentType,
            Self::ErrorDocument => Kind::ErrorDocument,
            Self::ContentLengthMismatch => Kind::ContentLengthMismatch,
            Self::DownloadSizeExceeded => Kind::DownloadSizeExceeded,
            Self::Decompression => Kind::Decompression,
            Self::ProductValidation => Kind::ProductValidation,
            Self::UnsupportedDistribution => Kind::UnsupportedDistribution,
        })
    }

    /// Stable name used in fetch reports: that of the
    /// [`failure`](Self::failure), or `no_candidate` or `catalog_unavailable`.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self.failure() {
            Some(kind) => kind.code(),
            None => match self {
                Self::NoCandidate => "no_candidate",
                _ => "catalog_unavailable",
            },
        }
    }

    /// The reason with this [`code`](Self::code). `unclassified`, the name of
    /// [`Unclassified`](Self::Unclassified) up to version 4.9.0, is read too.
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        if code == "unclassified" {
            return Some(Self::Unclassified);
        }
        Self::ALL
            .iter()
            .copied()
            .find(|reason| reason.code() == code)
    }

    /// Whether the center failed, as opposed to not having the product.
    #[must_use]
    pub const fn is_failure(self) -> bool {
        !matches!(
            self,
            Self::NoCandidate
                | Self::CatalogUnavailable
                | Self::OfflineCacheMiss
                | Self::ProductNotPublished
        )
    }
}
