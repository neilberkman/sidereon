//! Names of the failures of a product fetch.

use crate::data::DistributionSource;

use super::{
    is_retryable_product_status, product_request_target, ProductCredentialScope,
    ProductSourceOutcome,
};

/// Why the attempt at one source gave no product.
///
/// [`code`](Self::code) is the name that fetch reports use for an attempt. The
/// reason of an absent center has the same name, see
/// [`CenterAbsenceReason::from_failure`](super::CenterAbsenceReason::from_failure).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AcquisitionFailureKind {
    /// HTTP status 401 and no credentials were stated, or the stated ones have
    /// no entry for the login host.
    AuthenticationRequired,
    /// HTTP status 401 although credentials were stated, or the stated ones
    /// could not be read.
    AuthenticationFailed,
    /// HTTP status 403.
    AuthorizationDenied,
    /// The source does not have the product (yet): HTTP status 404 or FTP 550.
    ProductNotPublished,
    /// The source has withdrawn the product or its location: HTTP status 410.
    RetiredEndpoint,
    /// A redirect was refused.
    RedirectPolicyFailure,
    /// The address cannot be requested.
    MalformedUrl,
    /// No usable answer, see [`TransportFailureKind`].
    Transport,
    /// The HTTP client of the caller failed or gave no valid answer.
    HttpClient,
    /// Any other HTTP status from 100 to 599.
    HttpStatus,
    /// The content type is that of a web page and not of a product.
    InvalidContentType,
    /// The body is an error page and not a product.
    ErrorDocument,
    /// The body does not have the length that the header states.
    ContentLengthMismatch,
    /// The archive or the product is larger than the limit of the caller.
    DownloadSizeExceeded,
    /// The bytes do not have the expected checksum.
    ChecksumMismatch,
    /// The archive cannot be decompressed.
    Decompression,
    /// The content is not the requested product.
    ProductValidation,
    /// An entry of the cache or a local file cannot be read.
    CacheRead,
    /// An entry of the cache cannot be locked or written.
    CacheWrite,
    /// The cache does not hold the product and network access was not allowed.
    OfflineCacheMiss,
    /// The catalog has no location for the product at this source.
    UnsupportedDistribution,
    /// Any other failure. A report states its detail as text.
    Unclassified,
}

impl AcquisitionFailureKind {
    /// Every kind.
    pub const ALL: &'static [Self] = &[
        Self::AuthenticationRequired,
        Self::AuthenticationFailed,
        Self::AuthorizationDenied,
        Self::ProductNotPublished,
        Self::RetiredEndpoint,
        Self::RedirectPolicyFailure,
        Self::MalformedUrl,
        Self::Transport,
        Self::HttpClient,
        Self::HttpStatus,
        Self::InvalidContentType,
        Self::ErrorDocument,
        Self::ContentLengthMismatch,
        Self::DownloadSizeExceeded,
        Self::ChecksumMismatch,
        Self::Decompression,
        Self::ProductValidation,
        Self::CacheRead,
        Self::CacheWrite,
        Self::OfflineCacheMiss,
        Self::UnsupportedDistribution,
        Self::Unclassified,
    ];

    /// Stable name used in fetch reports.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::AuthenticationRequired => "authentication_required",
            Self::AuthenticationFailed => "authentication_failed",
            Self::AuthorizationDenied => "authorization_denied",
            Self::ProductNotPublished => "product_not_published",
            Self::RetiredEndpoint => "retired_endpoint",
            Self::RedirectPolicyFailure => "redirect_policy_failure",
            Self::MalformedUrl => "malformed_url",
            Self::Transport => "transport_failure",
            Self::HttpClient => "http_client_failure",
            Self::HttpStatus => "http_status",
            Self::InvalidContentType => "invalid_content_type",
            Self::ErrorDocument => "error_document",
            Self::ContentLengthMismatch => "content_length_mismatch",
            Self::DownloadSizeExceeded => "download_size_exceeded",
            Self::ChecksumMismatch => "checksum_mismatch",
            Self::Decompression => "decompression_failure",
            Self::ProductValidation => "product_validation_failure",
            Self::CacheRead => "cache_read_failure",
            Self::CacheWrite => "cache_write_failure",
            Self::OfflineCacheMiss => "offline_cache_miss",
            Self::UnsupportedDistribution => "unsupported_distribution",
            Self::Unclassified => "unclassified_failure",
        }
    }

    /// The kind with exactly this [`code`](Self::code).
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|kind| kind.code() == code)
    }

    /// The failure that a final HTTP status is, or `None` for 200 to 299.
    ///
    /// `credentials_stated` says whether the caller stated credentials. A
    /// status from 300 to 399 is final only if its redirect was refused. A
    /// number outside 100 to 599 is no HTTP status; the failure is then
    /// [`Transport`](Self::Transport) with
    /// [`TransportFailureKind::InvalidStatus`].
    #[must_use]
    pub const fn from_status(status: u16, credentials_stated: bool) -> Option<Self> {
        Some(match status {
            200..=299 => return None,
            300..=399 => Self::RedirectPolicyFailure,
            401 if credentials_stated => Self::AuthenticationFailed,
            401 => Self::AuthenticationRequired,
            403 => Self::AuthorizationDenied,
            404 => Self::ProductNotPublished,
            410 => Self::RetiredEndpoint,
            100..=599 => Self::HttpStatus,
            _ => Self::Transport,
        })
    }

    /// Whether the cause is on the caller's own host: the cache cannot be read,
    /// locked or written.
    ///
    /// Such a failure ends the whole fetch, also with
    /// [`CenterFailurePolicy::Record`](super::CenterFailurePolicy::Record). It
    /// says nothing about a center.
    #[must_use]
    pub const fn is_own_host(self) -> bool {
        matches!(self, Self::CacheRead | Self::CacheWrite)
    }
}

/// Why a request got no usable answer.
///
/// [`code`](Self::code) is the `detail` of a
/// [`transport_failure`](AcquisitionFailureKind::Transport) in fetch reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TransportFailureKind {
    /// No data within the time limit.
    Timeout,
    /// The connection could not be made or ended early, or an FTP server gave a
    /// reply below 500 that is no success.
    Connection,
    /// An FTP server refused for good, with a reply from 500 other than the 550
    /// for a missing file.
    FtpRefused,
    /// The answer had this number, which is no HTTP status from 100 to 599.
    InvalidStatus(i64),
    /// Any other failure of the transport.
    Other,
}

impl TransportFailureKind {
    /// Stable name: `timeout`, `connection`, `ftp_perm`, `http_<number>` or
    /// `other`.
    #[must_use]
    pub fn code(self) -> String {
        match self {
            Self::Timeout => "timeout".to_owned(),
            Self::Connection => "connection".to_owned(),
            Self::FtpRefused => "ftp_perm".to_owned(),
            Self::InvalidStatus(number) => format!("http_{number}"),
            Self::Other => "other".to_owned(),
        }
    }

    /// The kind with exactly this [`code`](Self::code). The number of
    /// `http_<number>` is not an HTTP status from 100 to 599.
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        let kind = match code {
            "timeout" => Self::Timeout,
            "connection" => Self::Connection,
            "ftp_perm" => Self::FtpRefused,
            "other" => Self::Other,
            _ => Self::InvalidStatus(code.strip_prefix("http_")?.parse().ok()?),
        };
        let status = matches!(kind, Self::InvalidStatus(100..=599));
        (!status && kind.code() == code).then_some(kind)
    }
}

/// The failure of one attempt, with what decides how a fetch goes on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct AcquisitionFailure<'a> {
    /// What failed.
    pub kind: AcquisitionFailureKind,
    /// The source that was asked.
    pub source: DistributionSource,
    /// The HTTP status of the last answer.
    pub status: Option<u16>,
    /// Why the transport failed, for [`AcquisitionFailureKind::Transport`].
    /// `None` counts as [`TransportFailureKind::Other`].
    pub transport: Option<TransportFailureKind>,
    /// The address that gave the last answer.
    pub url: Option<&'a str>,
}

impl<'a> AcquisitionFailure<'a> {
    /// A failure at a source, with nothing else known.
    #[must_use]
    pub const fn new(kind: AcquisitionFailureKind, source: DistributionSource) -> Self {
        Self {
            kind,
            source,
            status: None,
            transport: None,
            url: None,
        }
    }

    /// Set the HTTP status of the last answer.
    #[must_use]
    pub const fn with_status(mut self, status: Option<u16>) -> Self {
        self.status = status;
        self
    }

    /// Set why the transport failed.
    #[must_use]
    pub const fn with_transport(mut self, transport: Option<TransportFailureKind>) -> Self {
        self.transport = transport;
        self
    }

    /// Set the address that gave the last answer.
    #[must_use]
    pub const fn with_url(mut self, url: Option<&'a str>) -> Self {
        self.url = url;
        self
    }

    /// How the attempt counts for the next source and the next candidate.
    ///
    /// [`ProductSourceOutcome::LoginFailed`] is every failure of the login of a
    /// source that takes credentials, which is
    /// [`DistributionSource::NasaCddis`]: HTTP status 401 or 403, missing or
    /// unreadable credentials, and a web page from the login host in the place
    /// of the product. The status 401 or 403 of any other source is
    /// [`ProductSourceOutcome::Rejected`]. A failure of the caller's
    /// [`own host`](AcquisitionFailureKind::is_own_host) is
    /// [`ProductSourceOutcome::CacheFailed`].
    #[must_use]
    pub fn outcome(&self) -> ProductSourceOutcome {
        use AcquisitionFailureKind as Kind;
        let takes_credentials = matches!(self.source, DistributionSource::NasaCddis);
        match self.kind {
            Kind::ProductNotPublished => ProductSourceOutcome::NotPublished,
            Kind::OfflineCacheMiss => ProductSourceOutcome::OfflineMiss,
            Kind::RetiredEndpoint => ProductSourceOutcome::Retired,
            Kind::UnsupportedDistribution => ProductSourceOutcome::NotCarried,
            Kind::CacheRead | Kind::CacheWrite => ProductSourceOutcome::CacheFailed,
            Kind::Transport => match self.transport {
                Some(TransportFailureKind::FtpRefused | TransportFailureKind::InvalidStatus(_)) => {
                    ProductSourceOutcome::Rejected
                }
                _ => ProductSourceOutcome::Unavailable,
            },
            Kind::HttpStatus if self.status.is_some_and(is_retryable_product_status) => {
                ProductSourceOutcome::Unavailable
            }
            Kind::AuthenticationRequired
            | Kind::AuthenticationFailed
            | Kind::AuthorizationDenied
                if takes_credentials =>
            {
                ProductSourceOutcome::LoginFailed
            }
            Kind::InvalidContentType | Kind::ErrorDocument
                if takes_credentials && self.url.is_some_and(is_login_host) =>
            {
                ProductSourceOutcome::LoginFailed
            }
            _ => ProductSourceOutcome::Rejected,
        }
    }
}

fn is_login_host(address: &str) -> bool {
    product_request_target(DistributionSource::NasaCddis, address)
        .is_ok_and(|target| target.credentials == ProductCredentialScope::EarthdataLogin)
}
