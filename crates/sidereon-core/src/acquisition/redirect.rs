//! Which address a product request or a redirect may go to.

use core::fmt;

use crate::data::{allowed_hosts, DistributionSource, CDDIS_ARCHIVE_HOST, EARTHDATA_LOGIN_HOST};

/// Number of redirects that are followed for one product request.
pub const MAX_PRODUCT_REDIRECTS: u8 = 8;

/// AIUB's web and download hosts, which hand downloads to an object store.
const AIUB_WEB_HOST: &str = "www.aiub.unibe.ch";
const AIUB_DOWNLOAD_HOST: &str = "download.aiub.unibe.ch";
const AIUB_OBJECT_STORE_SUFFIX: &str = ".s3.cloud.switch.ch";

/// Which credentials a request to a checked address may carry.
///
/// Build the headers of every request anew from this value. Nothing is carried
/// over from the request before a redirect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ProductCredentialScope {
    /// No credential.
    None,
    /// NASA CDDIS archive: a bearer token, if the caller has one. Never a
    /// user name and password.
    EarthdataArchive,
    /// Earthdata Login: a bearer token, or without a token the user name and
    /// password.
    EarthdataLogin,
}

impl ProductCredentialScope {
    /// Stable code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::EarthdataArchive => "earthdata_archive",
            Self::EarthdataLogin => "earthdata_login",
        }
    }
}

/// A checked address.
///
/// Send the request to exactly [`url`](Self::url). Its scheme is always
/// `https`. The `Debug` output leaves out the query, which can hold a login
/// code.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ProductRequestTarget {
    /// Complete `https` URL without user information and fragment.
    pub url: String,
    /// Host of the URL in lower case.
    pub host: String,
    /// Credentials that the request may carry.
    pub credentials: ProductCredentialScope,
    /// Whether the redirect named `http` and was changed to `https`.
    pub upgraded_from_http: bool,
}

impl fmt::Debug for ProductRequestTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let url = self.url.split('?').next().unwrap_or_default();
        f.debug_struct("ProductRequestTarget")
            .field("url", &url)
            .field("host", &self.host)
            .field("credentials", &self.credentials)
            .field("upgraded_from_http", &self.upgraded_from_http)
            .finish()
    }
}

/// Why an address is not requested.
///
/// Neither `Debug` nor `Display` contains any part of the address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ProductRequestRefusal {
    /// The value is empty, is not a URL or URL reference, or holds a space, a
    /// control character, a backslash or a non-ASCII character.
    MalformedUrl,
    /// The scheme is neither `http` nor `https`.
    UnsupportedScheme,
    /// The address is `http` where that is not changed to `https`.
    InsecureScheme,
    /// The address holds user information.
    UserInfo,
    /// The port is not allowed.
    Port,
    /// The host is not allowed for the source.
    Host,
    /// [`MAX_PRODUCT_REDIRECTS`] redirects were followed already.
    TooManyRedirects,
}

impl ProductRequestRefusal {
    /// Stable code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::MalformedUrl => "malformed_url",
            Self::UnsupportedScheme => "unsupported_scheme",
            Self::InsecureScheme => "insecure_scheme",
            Self::UserInfo => "user_info",
            Self::Port => "port",
            Self::Host => "host",
            Self::TooManyRedirects => "too_many_redirects",
        }
    }
}

impl fmt::Display for ProductRequestRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::MalformedUrl => "the address is malformed",
            Self::UnsupportedScheme => "the address scheme is not supported",
            Self::InsecureScheme => "the address is not https",
            Self::UserInfo => "the address contains user information",
            Self::Port => "the address port is not allowed",
            Self::Host => "the address host is not allowed for this source",
            Self::TooManyRedirects => "too many redirects",
        })
    }
}

impl std::error::Error for ProductRequestRefusal {}

/// Check the first address of a product request.
///
/// `http` is refused. [`DistributionSource::NasaCddis`] allows exactly the
/// CDDIS archive and Earthdata Login hosts on port 443.
/// [`DistributionSource::Direct`] allows the other cataloged hosts
/// ([`allowed_hosts`]) and AIUB's object store, on any port, without
/// credentials. An `ftp` address is refused here; an anonymous FTP archive is
/// not reached through this function. Local and in-memory sources have no
/// address, so every host is refused for them.
pub fn product_request_target(
    source: DistributionSource,
    url: &str,
) -> Result<ProductRequestTarget, ProductRequestRefusal> {
    let reference = Reference::parse(url)?;
    // A first address has to be absolute.
    let scheme = reference
        .scheme
        .ok_or(ProductRequestRefusal::MalformedUrl)?;
    let address = Address::check(source, scheme, &reference, Http::Refuse)?;
    if !first_host_allowed(source, &address.host) {
        return Err(ProductRequestRefusal::Host);
    }
    address.into_target(source)
}

/// Check the `Location` of a redirect and return the address to request next.
///
/// `current` is the address that answered with the redirect, as an earlier
/// call returned it. `location` is the header value, or an empty string if
/// there is none; it may be relative. `redirects_followed` is the number of
/// redirects followed before this one.
///
/// For [`DistributionSource::NasaCddis`] a redirect to `http` on one of its
/// two hosts, with no port or port 80, becomes the same address over `https`.
/// Every other `http` redirect is refused. A direct source may redirect within
/// its own host and from AIUB's web host to its download host and object
/// store.
pub fn resolve_product_redirect(
    source: DistributionSource,
    current: &str,
    location: &str,
    redirects_followed: u8,
) -> Result<ProductRequestTarget, ProductRequestRefusal> {
    if redirects_followed >= MAX_PRODUCT_REDIRECTS {
        return Err(ProductRequestRefusal::TooManyRedirects);
    }
    let current = product_request_target(source, current)?;
    let base = Reference::parse(&current.url)?;
    let mut target = Reference::parse(location)?;
    let joined;
    if target.scheme.is_none() && target.authority.is_none() {
        target.authority = base.authority;
        if target.path.is_empty() {
            target.path = base.path;
            target.query = target.query.or(base.query);
        } else if !target.path.starts_with('/') {
            let directory = base.path.rfind('/').map_or("/", |end| &base.path[..=end]);
            joined = format!("{directory}{}", target.path);
            target.path = &joined;
        }
    }
    let http = match source {
        DistributionSource::NasaCddis => Http::Upgrade,
        _ => Http::Refuse,
    };
    let scheme = target.scheme.unwrap_or("https");
    let address = Address::check(source, scheme, &target, http)?;
    if !redirect_host_allowed(source, &current.host, &address.host) {
        return Err(ProductRequestRefusal::Host);
    }
    address.into_target(source)
}

fn first_host_allowed(source: DistributionSource, host: &str) -> bool {
    match source {
        DistributionSource::NasaCddis => earthdata_scope(host).is_some(),
        DistributionSource::Direct => {
            earthdata_scope(host).is_none()
                && (allowed_hosts().contains(&host) || is_aiub_object_store(host))
        }
        DistributionSource::LocalFile | DistributionSource::InMemory => false,
    }
}

fn redirect_host_allowed(source: DistributionSource, from: &str, to: &str) -> bool {
    match source {
        DistributionSource::NasaCddis => earthdata_scope(to).is_some(),
        DistributionSource::Direct => {
            from == to
                || (from == AIUB_WEB_HOST && to == AIUB_DOWNLOAD_HOST)
                || (matches!(from, AIUB_WEB_HOST | AIUB_DOWNLOAD_HOST) && is_aiub_object_store(to))
        }
        DistributionSource::LocalFile | DistributionSource::InMemory => false,
    }
}

/// The two hosts that credentials may go to. Exact names, no pattern.
fn earthdata_scope(host: &str) -> Option<ProductCredentialScope> {
    match host {
        CDDIS_ARCHIVE_HOST => Some(ProductCredentialScope::EarthdataArchive),
        EARTHDATA_LOGIN_HOST => Some(ProductCredentialScope::EarthdataLogin),
        _ => None,
    }
}

fn is_aiub_object_store(host: &str) -> bool {
    host.strip_suffix(AIUB_OBJECT_STORE_SUFFIX)
        .is_some_and(|bucket| {
            bucket.split('.').all(|label| {
                !label.is_empty()
                    && label
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            })
        })
}

/// What happens to an `http` address.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Http {
    Refuse,
    Upgrade,
}

/// URL reference split into its RFC 3986 parts. The fragment is dropped.
struct Reference<'a> {
    scheme: Option<&'a str>,
    authority: Option<&'a str>,
    path: &'a str,
    query: Option<&'a str>,
}

impl<'a> Reference<'a> {
    fn parse(value: &'a str) -> Result<Self, ProductRequestRefusal> {
        let printable = value
            .bytes()
            .all(|byte| (0x21..0x7f).contains(&byte) && byte != b'\\');
        if value.is_empty() || !printable {
            return Err(ProductRequestRefusal::MalformedUrl);
        }
        let value = value.split_once('#').map_or(value, |(before, _)| before);

        // A colon before the first slash or question mark ends the scheme.
        let (scheme, rest) = match value.find([':', '/', '?']) {
            Some(end) if value.as_bytes()[end] == b':' => {
                let scheme = &value[..end];
                let valid = scheme.starts_with(|first: char| first.is_ascii_alphabetic())
                    && scheme
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || b"+-.".contains(&byte));
                if !valid {
                    return Err(ProductRequestRefusal::MalformedUrl);
                }
                (Some(scheme), &value[end + 1..])
            }
            _ => (None, value),
        };
        let (authority, rest) = match rest.strip_prefix("//") {
            Some(rest) => {
                let end = rest.find(['/', '?']).unwrap_or(rest.len());
                (Some(&rest[..end]), &rest[end..])
            }
            None => (None, rest),
        };
        let (path, query) = match rest.split_once('?') {
            Some((path, query)) => (path, Some(query)),
            None => (rest, None),
        };
        Ok(Self {
            scheme,
            authority,
            path,
            query,
        })
    }
}

/// Checked parts of an absolute address. The scheme is `https` by definition.
struct Address<'a> {
    host: String,
    /// Port other than 443, for direct sources only.
    port: Option<&'a str>,
    path: String,
    query: Option<&'a str>,
    upgraded_from_http: bool,
}

impl<'a> Address<'a> {
    /// Check scheme, user information, host syntax and port, in this order.
    fn check(
        source: DistributionSource,
        scheme: &str,
        reference: &Reference<'a>,
        http: Http,
    ) -> Result<Self, ProductRequestRefusal> {
        let is_http = scheme.eq_ignore_ascii_case("http");
        if !is_http && !scheme.eq_ignore_ascii_case("https") {
            return Err(ProductRequestRefusal::UnsupportedScheme);
        }
        let authority = reference
            .authority
            .ok_or(ProductRequestRefusal::MalformedUrl)?;
        if is_http && http == Http::Refuse {
            return Err(ProductRequestRefusal::InsecureScheme);
        }
        if authority.contains('@') {
            return Err(ProductRequestRefusal::UserInfo);
        }
        // No allowed host is an IP literal.
        if authority.starts_with('[') {
            return Err(ProductRequestRefusal::Host);
        }
        let (host, port) = match authority.split_once(':') {
            Some((host, port)) => (host, port),
            None => (authority, ""),
        };
        if host.is_empty() {
            return Err(ProductRequestRefusal::MalformedUrl);
        }
        let host = host.to_ascii_lowercase();
        // With credentials involved the host decides before the port, so that a
        // foreign host is always reported as such.
        if source != DistributionSource::Direct && earthdata_scope(&host).is_none() {
            return Err(ProductRequestRefusal::Host);
        }
        let default_port = if is_http { "80" } else { "443" };
        let port = match port {
            "" => None,
            port if port == default_port => None,
            port if source == DistributionSource::Direct
                && port.bytes().all(|byte| byte.is_ascii_digit())
                && port.parse::<u16>().is_ok_and(|number| number != 0) =>
            {
                Some(port)
            }
            _ => return Err(ProductRequestRefusal::Port),
        };
        Ok(Self {
            host,
            port,
            path: remove_dot_segments(reference.path),
            query: reference.query,
            upgraded_from_http: is_http,
        })
    }

    fn into_target(
        self,
        source: DistributionSource,
    ) -> Result<ProductRequestTarget, ProductRequestRefusal> {
        let credentials = match source {
            DistributionSource::NasaCddis => {
                earthdata_scope(&self.host).ok_or(ProductRequestRefusal::Host)?
            }
            _ => ProductCredentialScope::None,
        };
        let mut url = format!("https://{}", self.host);
        if let Some(port) = self.port {
            url.push(':');
            url.push_str(port);
        }
        url.push_str(&self.path);
        if let Some(query) = self.query {
            url.push('?');
            url.push_str(query);
        }
        Ok(ProductRequestTarget {
            url,
            host: self.host,
            credentials,
            upgraded_from_http: self.upgraded_from_http,
        })
    }
}

/// RFC 3986 section 5.2.4 for an absolute path. An empty path becomes `/`.
fn remove_dot_segments(path: &str) -> String {
    let mut kept: Vec<&str> = Vec::new();
    let mut segments = path.strip_prefix('/').unwrap_or(path).split('/').peekable();
    while let Some(segment) = segments.next() {
        let last = segments.peek().is_none();
        match segment {
            "." | ".." => {
                if segment == ".." {
                    kept.pop();
                }
                if last {
                    kept.push("");
                }
            }
            _ => kept.push(segment),
        }
    }
    format!("/{}", kept.join("/"))
}
