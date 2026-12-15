//! Caster addresses and the byte streams the live monitor reads.
//!
//! `--ntrip` takes `https://host[:port][/]`, `http://host[:port][/]` or a bare
//! `host[:port]`. The scheme is matched without regard to ASCII case.
//!
//! - `https://` connects with TLS 1.2 or 1.3, on port 443 unless the URL gives
//!   a port (RFC 9110 section 4.2.2). The caster's certificate chain is checked
//!   against the Mozilla root set built into the binary and its name against
//!   the URL host. The NTRIP request is sent only after the handshake and both
//!   checks succeed; a failed handshake is a connection failure, with no
//!   request and no plaintext retry.
//! - `http://` and a bare host connect with plain TCP, on port 2101, the NTRIP
//!   caster port, unless a port is given.
//!
//! A caster URL ends at its host and port: the mountpoint is given with
//! `--mount`, and credentials with `--user` and `--pass` or the environment, so
//! a path, query, fragment or user information in the URL is refused. Any
//! other scheme, a missing host and an invalid port are refused before a
//! connection is attempted.
//!
//! `--tcp` takes a bare `host[:port]` for a raw RTCM stream over plain TCP,
//! defaulting to port 2101, and is never a URL.

use std::io::{self, Read, Write};
use std::net::{Ipv6Addr, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};

/// The port of a bare caster or an `http://` caster URL without one.
pub(crate) const NTRIP_DEFAULT_PORT: u16 = 2101;
/// The port of an `https://` caster URL without one.
pub(crate) const HTTPS_DEFAULT_PORT: u16 = 443;
/// The longest a TLS handshake may wait for the caster at each step.
const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// How the live monitor reaches an NTRIP caster.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Transport {
    /// Plain TCP, for a bare `host[:port]` or an `http://` URL.
    Plain,
    /// Verified TLS, for an `https://` URL.
    Tls,
}

/// A caster host, port and transport taken from `--ntrip`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CasterAddress {
    /// Host as written, with an IPv6 literal kept in brackets.
    pub host: String,
    pub port: u16,
    pub transport: Transport,
}

/// Reads the `--ntrip` value.
pub(crate) fn parse_ntrip_caster(value: &str) -> Result<CasterAddress> {
    const FORMS: &str = "use https://host[:port]/, http://host[:port]/ or host[:port]";
    if value.contains('@') {
        bail!(
            "--ntrip must not contain credentials; use --user and --pass, or \
             SIDEREON_NTRIP_USER and SIDEREON_NTRIP_PASSWORD"
        );
    }
    let (transport, default_port, authority) = match value.split_once("://") {
        Some((scheme, rest)) => {
            let (transport, default_port) = match scheme.to_ascii_lowercase().as_str() {
                "https" => (Transport::Tls, HTTPS_DEFAULT_PORT),
                "http" => (Transport::Plain, NTRIP_DEFAULT_PORT),
                _ if is_uri_scheme(scheme) => {
                    bail!("--ntrip: unsupported URL scheme `{scheme}`; {FORMS}")
                }
                _ => bail!("--ntrip: malformed URL scheme; {FORMS}"),
            };
            let (authority, tail) = match rest.find(['/', '?', '#']) {
                Some(index) => rest.split_at(index),
                None => (rest, ""),
            };
            if !(tail.is_empty() || tail == "/") {
                bail!(
                    "--ntrip: a caster URL ends at its host and port; give the \
                     mountpoint with --mount"
                );
            }
            (transport, default_port, authority)
        }
        None => {
            if value.contains(['/', '?', '#']) {
                bail!("--ntrip: {FORMS}");
            }
            (Transport::Plain, NTRIP_DEFAULT_PORT, value)
        }
    };
    let (host, port) = split_host_port(authority, default_port, "ntrip")?;
    if transport == Transport::Tls {
        server_name(&host).with_context(|| format!("--ntrip: {host} is not a TLS server name"))?;
    }
    Ok(CasterAddress {
        host,
        port,
        transport,
    })
}

/// Reads the `--tcp` value: a bare `host[:port]`, defaulting to port 2101.
pub(crate) fn parse_tcp_source(value: &str) -> Result<(String, u16)> {
    if value.contains("://") {
        bail!("--tcp takes host[:port] for a raw RTCM stream; give caster URLs with --ntrip");
    }
    split_host_port(value, NTRIP_DEFAULT_PORT, "tcp")
}

/// RFC 3986 `scheme`: a letter, then letters, digits, `+`, `-` or `.`.
fn is_uri_scheme(text: &str) -> bool {
    let mut bytes = text.bytes();
    bytes.next().is_some_and(|b| b.is_ascii_alphabetic())
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

fn split_host_port(text: &str, default_port: u16, flag: &str) -> Result<(String, u16)> {
    let (host, port_text) = if let Some(after) = text.strip_prefix('[') {
        let Some((inner, rest)) = after.split_once(']') else {
            bail!("--{flag}: unterminated IPv6 address");
        };
        if inner.parse::<Ipv6Addr>().is_err() {
            bail!("--{flag}: invalid IPv6 address [{inner}]");
        }
        let port_text = if rest.is_empty() {
            None
        } else if let Some(port_text) = rest.strip_prefix(':') {
            Some(port_text)
        } else {
            bail!("--{flag}: expected :port after [{inner}]");
        };
        (&text[..inner.len() + 2], port_text)
    } else {
        match text.split_once(':') {
            Some((_, rest)) if rest.contains(':') => {
                bail!("--{flag}: write an IPv6 address in brackets, as [address]:port")
            }
            Some((host, port_text)) => (host, Some(port_text)),
            None => (text, None),
        }
    };
    if host.is_empty() {
        bail!("--{flag} must include a host");
    }
    if host.bytes().any(|b| {
        b.is_ascii_control() || b.is_ascii_whitespace() || matches!(b, b'/' | b'?' | b'#' | b'@')
    }) {
        bail!("--{flag}: invalid host");
    }
    let port = match port_text {
        None => default_port,
        Some(port_text) => match port_text.parse::<u16>() {
            Ok(port) if port != 0 && port_text.bytes().all(|b| b.is_ascii_digit()) => port,
            _ => bail!("--{flag}: invalid TCP port {port_text}"),
        },
    };
    Ok((host.to_string(), port))
}

/// The TLS server name for a host, without the brackets of an IPv6 literal.
fn server_name(host: &str) -> Result<ServerName<'static>> {
    let bare = host
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host);
    Ok(ServerName::try_from(bare)?.to_owned())
}

/// The Mozilla root set built into the binary.
pub(crate) fn mozilla_roots() -> RootCertStore {
    RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    }
}

/// TLS 1.2 and 1.3 client settings that verify a caster's certificate chain
/// against `roots` and its name against the URL host, without a client
/// certificate. Sessions are not resumed, so every connection, reconnects
/// included, completes a full handshake and verifies the certificate again.
pub(crate) fn tls_client_config(roots: RootCertStore) -> Result<Arc<ClientConfig>> {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .context("select TLS protocol versions")?
        .with_root_certificates(roots)
        .with_no_client_auth();
    config.resumption = rustls::client::Resumption::disabled();
    Ok(Arc::new(config))
}

/// A connected caster or raw RTCM source.
pub(crate) enum LiveStream {
    Plain(TcpStream),
    Tls(Box<StreamOwned<ClientConnection, TcpStream>>),
}

impl LiveStream {
    /// Connects over TCP and, when `tls` is given, completes and verifies the
    /// TLS handshake before returning. Nothing is written to the stream after
    /// a failed handshake.
    pub(crate) fn connect(host: &str, port: u16, tls: Option<Arc<ClientConfig>>) -> Result<Self> {
        let tcp = TcpStream::connect(format!("{host}:{port}"))
            .with_context(|| format!("connect to {host}:{port}"))?;
        match tls {
            None => Ok(Self::Plain(tcp)),
            Some(config) => {
                let stream = tls_handshake(tcp, host, config)
                    .with_context(|| format!("TLS handshake with {host}:{port}"))?;
                Ok(Self::Tls(Box::new(stream)))
            }
        }
    }

    fn tcp(&self) -> &TcpStream {
        match self {
            Self::Plain(stream) => stream,
            Self::Tls(stream) => stream.get_ref(),
        }
    }

    pub(crate) fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.tcp().set_read_timeout(timeout)
    }

    /// Whether the stream is TLS.
    #[cfg(test)]
    pub(crate) fn is_tls(&self) -> bool {
        matches!(self, Self::Tls(_))
    }

    /// The verified certificate chain the caster presented over TLS.
    #[cfg(test)]
    pub(crate) fn peer_certificates(&self) -> Option<Vec<Vec<u8>>> {
        match self {
            Self::Plain(_) => None,
            Self::Tls(stream) => stream.conn.peer_certificates().map(|chain| {
                chain
                    .iter()
                    .map(|certificate| certificate.as_ref().to_vec())
                    .collect()
            }),
        }
    }
}

fn tls_handshake(
    mut tcp: TcpStream,
    host: &str,
    config: Arc<ClientConfig>,
) -> Result<StreamOwned<ClientConnection, TcpStream>> {
    let mut connection = ClientConnection::new(config, server_name(host)?)?;
    tcp.set_read_timeout(Some(TLS_HANDSHAKE_TIMEOUT))?;
    tcp.set_write_timeout(Some(TLS_HANDSHAKE_TIMEOUT))?;
    let deadline = Instant::now() + TLS_HANDSHAKE_TIMEOUT;
    while connection.is_handshaking() {
        if Instant::now() >= deadline {
            bail!("timed out");
        }
        connection.complete_io(&mut tcp)?;
    }
    tcp.set_write_timeout(None)?;
    Ok(StreamOwned::new(connection, tcp))
}

impl Read for LiveStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(stream) => stream.read(buf),
            Self::Tls(stream) => stream.read(buf),
        }
    }
}

impl Write for LiveStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(stream) => stream.write(buf),
            Self::Tls(stream) => stream.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(stream) => stream.flush(),
            Self::Tls(stream) => stream.flush(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caster(host: &str, port: u16, transport: Transport) -> CasterAddress {
        CasterAddress {
            host: host.to_string(),
            port,
            transport,
        }
    }

    fn refusal(value: &str) -> String {
        format!(
            "{:#}",
            parse_ntrip_caster(value).expect_err("value is refused")
        )
    }

    #[test]
    fn https_caster_url_selects_tls_on_port_443() {
        for value in [
            "https://caster.example.com/",
            "https://caster.example.com",
            "HTTPS://caster.example.com/",
        ] {
            assert_eq!(
                parse_ntrip_caster(value).expect("caster"),
                caster("caster.example.com", 443, Transport::Tls),
                "{value}"
            );
        }
    }

    #[test]
    fn explicit_ports_are_kept_for_every_form() {
        assert_eq!(
            parse_ntrip_caster("https://caster.example.com:2101/").expect("caster"),
            caster("caster.example.com", 2101, Transport::Tls)
        );
        assert_eq!(
            parse_ntrip_caster("https://caster.example.com:8443").expect("caster"),
            caster("caster.example.com", 8443, Transport::Tls)
        );
        assert_eq!(
            parse_ntrip_caster("http://caster.example.com:443/").expect("caster"),
            caster("caster.example.com", 443, Transport::Plain)
        );
        assert_eq!(
            parse_ntrip_caster("caster.example.com:443").expect("caster"),
            caster("caster.example.com", 443, Transport::Plain)
        );
        assert_eq!(
            parse_ntrip_caster("https://[2001:db8::1]:2102/").expect("caster"),
            caster("[2001:db8::1]", 2102, Transport::Tls)
        );
    }

    #[test]
    fn bare_caster_is_plain_tcp_on_port_2101() {
        assert_eq!(
            parse_ntrip_caster("caster.example.com").expect("caster"),
            caster("caster.example.com", 2101, Transport::Plain)
        );
        assert_eq!(
            parse_ntrip_caster("caster.example.com:2102").expect("caster"),
            caster("caster.example.com", 2102, Transport::Plain)
        );
        assert_eq!(
            parse_ntrip_caster("[2001:db8::1]").expect("caster"),
            caster("[2001:db8::1]", 2101, Transport::Plain)
        );
    }

    #[test]
    fn http_caster_url_is_plain_tcp_on_port_2101() {
        for value in ["http://caster.example.com/", "Http://caster.example.com"] {
            assert_eq!(
                parse_ntrip_caster(value).expect("caster"),
                caster("caster.example.com", 2101, Transport::Plain),
                "{value}"
            );
        }
    }

    #[test]
    fn unsupported_schemes_are_refused() {
        for scheme in ["ntrip", "ftp", "tcp", "wss"] {
            let text = refusal(&format!("{scheme}://caster.example.com/"));
            assert!(
                text.contains(&format!("unsupported URL scheme `{scheme}`")),
                "{text}"
            );
        }
        assert!(refusal("://caster.example.com/").contains("malformed URL scheme"));
        assert!(refusal("1https://caster.example.com/").contains("malformed URL scheme"));
    }

    #[test]
    fn missing_hosts_are_refused() {
        for value in [
            "https://",
            "https:///",
            "https://:443/",
            "http://",
            ":2101",
            "https://[]/",
        ] {
            let text = refusal(value);
            assert!(
                text.contains("--ntrip must include a host")
                    || text.contains("invalid IPv6 address"),
                "{value}: {text}"
            );
        }
    }

    #[test]
    fn malformed_ports_and_hosts_are_refused() {
        for (value, expected) in [
            ("https://caster.example.com:0/", "invalid TCP port 0"),
            (
                "https://caster.example.com:65536/",
                "invalid TCP port 65536",
            ),
            ("https://caster.example.com:+443/", "invalid TCP port +443"),
            ("https://caster.example.com:/", "invalid TCP port "),
            ("caster.example.com:port", "invalid TCP port port"),
            ("https://2001:db8::1/", "IPv6 address in brackets"),
            ("https://[2001:db8::1/", "unterminated IPv6 address"),
            ("https://[2001:db8::1]x/", "expected :port"),
            ("https://caster..example.com/", "is not a TLS server name"),
            ("https://caster example.com/", "invalid host"),
            ("caster\texample.com", "invalid host"),
        ] {
            let text = refusal(value);
            assert!(text.contains(expected), "{value}: {text}");
        }
    }

    #[test]
    fn caster_urls_end_at_host_and_port() {
        for value in [
            "https://caster.example.com/example",
            "https://caster.example.com//",
            "https://caster.example.com/?a=1",
            "https://caster.example.com#x",
        ] {
            assert!(
                refusal(value).contains("give the mountpoint with --mount"),
                "{value}"
            );
        }
        assert!(refusal("caster.example.com/example").contains("use https://host[:port]/"));
    }

    /// A URL with user information is refused without repeating it.
    #[test]
    fn credentials_in_caster_urls_are_refused_without_echo() {
        for value in [
            "https://dummy-user:dummy-secret@caster.example.com/",
            "dummy-user:dummy-secret@caster.example.com:2101",
            "ntrip://dummy-user:dummy-secret@caster.example.com/",
        ] {
            let text = refusal(value);
            assert!(text.contains("must not contain credentials"), "{text}");
            assert!(!text.contains("dummy-secret"), "{text}");
            assert!(!text.contains("dummy-user"), "{text}");
        }
    }

    #[test]
    fn raw_tcp_source_stays_host_and_port() {
        assert_eq!(
            parse_tcp_source("192.168.0.1:5000").expect("source"),
            ("192.168.0.1".to_string(), 5000)
        );
        assert_eq!(
            parse_tcp_source("receiver.local").expect("source"),
            ("receiver.local".to_string(), 2101)
        );
        assert_eq!(
            parse_tcp_source("[::1]:5000").expect("source"),
            ("[::1]".to_string(), 5000)
        );
        for value in ["https://caster.example.com/", "http://192.168.0.1:5000"] {
            let text = format!("{:#}", parse_tcp_source(value).expect_err("refused"));
            assert!(text.contains("give caster URLs with --ntrip"), "{text}");
        }
        let text = format!("{:#}", parse_tcp_source(":5000").expect_err("refused"));
        assert!(text.contains("--tcp must include a host"), "{text}");
    }
}
