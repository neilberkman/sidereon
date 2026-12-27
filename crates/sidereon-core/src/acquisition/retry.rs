//! How often and how long a product request is tried.

use core::time::Duration;

use crate::exact_cache::DEFAULT_WAIT_TIMEOUT;

/// Number of times one address is requested by default, the first included.
///
/// With [`DEFAULT_PRODUCT_RETRY_WAIT`] a request that keeps failing waits 1.5 s
/// in all before the next source of a list is asked. An outage that is longer
/// than that is not ended by a fourth request a few seconds later.
pub const DEFAULT_PRODUCT_REQUEST_ATTEMPTS: u8 = 3;

/// Largest number of times a caller may ask for one address to be requested.
///
/// The wait doubles before each attempt, so the last of 32 attempts already
/// comes decades after the first at the default wait. A larger number is a
/// mistake in the request.
pub const MAX_PRODUCT_REQUEST_ATTEMPTS: u8 = 32;

/// Wait between the first attempt and the second. It doubles before each later
/// attempt.
pub const DEFAULT_PRODUCT_RETRY_WAIT: Duration = Duration::from_millis(500);

/// Time without data after which a request is given up: until the connection
/// stands, until the response begins, and between two parts of its body.
///
/// It does not limit the whole transfer, as [`DEFAULT_PRODUCT_TOTAL_TIMEOUT`]
/// does. A large product on a slow line takes longer than this while data keeps
/// arriving.
pub const DEFAULT_PRODUCT_STALL_TIMEOUT: Duration = Duration::from_secs(30);

/// Time after which the download of one address is given up, whatever has
/// arrived: all attempts with their redirects and the waits between them.
///
/// [`DEFAULT_PRODUCT_STALL_TIMEOUT`] does not end a download from which a part
/// arrives now and then. In this time 64 MB arrive at 0.6 Mbit/s. It is half of
/// [`DEFAULT_EXACT_CACHE_LOCK_TIMEOUT`], so that a caller waiting for the product
/// that another one downloads sees that download end.
pub const DEFAULT_PRODUCT_TOTAL_TIMEOUT: Duration = Duration::from_secs(900);

/// Time to wait by default for the lock of an entry in the exact product cache.
///
/// The holder of the lock may be downloading the product, which takes longer
/// than [`DEFAULT_PRODUCT_STALL_TIMEOUT`] on a slow line or after one attempt
/// without data. The system releases the lock of a process that ends. The wait is
/// therefore the one for another owner's download in
/// [`ExactCacheSingleFlightOptions::wait_timeout`](crate::exact_cache::ExactCacheSingleFlightOptions::wait_timeout),
/// 30 minutes.
pub const DEFAULT_EXACT_CACHE_LOCK_TIMEOUT: Duration = DEFAULT_WAIT_TIMEOUT;

/// Whether another attempt at the same address may succeed after the HTTP
/// status `status`: 408 (request timeout), 429 (too many requests) and the
/// server errors 500 to 599.
///
/// Every other status describes the request or the product, and a repeated
/// request gets it again. Numbers from 600 are no HTTP status. A source that
/// still gives one of the accepted statuses after the last attempt is
/// [`ProductSourceOutcome::Unavailable`](super::ProductSourceOutcome::Unavailable).
#[must_use]
pub const fn is_retryable_product_status(status: u16) -> bool {
    matches!(status, 408 | 429 | 500..=599)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statuses_that_can_pass() {
        let retried: Vec<u16> = (0..=u16::MAX)
            .filter(|&status| is_retryable_product_status(status))
            .collect();
        let expected: Vec<u16> = [408, 429].into_iter().chain(500..=599).collect();
        assert_eq!(retried, expected);
    }

    #[test]
    fn default_values() {
        assert_eq!(DEFAULT_PRODUCT_REQUEST_ATTEMPTS, 3);
        assert_eq!(MAX_PRODUCT_REQUEST_ATTEMPTS, 32);
        assert_eq!(DEFAULT_PRODUCT_RETRY_WAIT.as_millis(), 500);
        assert_eq!(DEFAULT_PRODUCT_STALL_TIMEOUT.as_secs(), 30);
        assert_eq!(DEFAULT_PRODUCT_TOTAL_TIMEOUT.as_secs(), 900);
        assert_eq!(DEFAULT_EXACT_CACHE_LOCK_TIMEOUT.as_secs(), 1_800);
        assert_eq!(
            DEFAULT_EXACT_CACHE_LOCK_TIMEOUT,
            crate::exact_cache::ExactCacheSingleFlightOptions::default().wait_timeout
        );
    }
}
