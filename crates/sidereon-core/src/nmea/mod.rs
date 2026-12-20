//! Sans-I/O NMEA 0183 sentence parsing and writing.

#![warn(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

mod epoch;
mod fields;
mod sentence;
#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;
mod write;

pub use crate::format::{Diagnostics, Parsed, RecordRef, Skip, SkipReason, Warning, WarningKind};
pub use crate::validate::FieldError;
pub use epoch::{EpochSnapshot, GsaEntry, GsvGroup, NmeaAccumulator, NmeaChunkOutput};
pub use fields::{
    Gga, GgaQuality, Gll, Gns, GnsMode, Gsa, GsaFixMode, GsaSelectionMode, Gst, Gsv, GsvSatellite,
    Hdt, NmeaChecksumState, NmeaCoordinate, NmeaDate, NmeaSatNumber, NmeaSignalId, NmeaTalker,
    NmeaTime, ProprietarySentence, Rmc, RmcStatus, Rot, Ths, ThsMode, Vtg, Zda,
};
pub use sentence::{NmeaBody, NmeaMessage, NmeaMessageBody, NmeaParseOptions, NmeaSentence};
pub use write::{
    write_gga, write_gns, write_gst, write_hdt, write_proprietary, write_rot, write_ths, write_vtg,
};

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
/// Errors raised while framing, decoding, or writing an NMEA sentence.
/// Forgiving stream entry points convert these errors into typed skips in their [`Diagnostics`].
pub enum NmeaError {
    #[error("not an NMEA sentence: {reason}")]
    /// The input has no usable NMEA framing, contains a non-ASCII byte, exceeds the sentence length cap, or has a malformed checksum token.
    NotFramed {
        /// A parser reason such as `no NMEA start delimiter`, `sentence over length cap`, `non-ASCII byte`, or `malformed checksum`.
        reason: &'static str,
    },
    #[error("checksum mismatch: computed {computed:02X}, stated {stated:02X}")]
    /// The XOR checksum calculated from the sentence body differs from the stated checksum.
    ChecksumMismatch {
        /// The checksum calculated by XORing the sentence body bytes.
        computed: u8,
        /// The hexadecimal checksum supplied after the sentence body.
        stated: u8,
    },
    #[error("unsupported sentence type {address}")]
    /// The delimiter is `!`, the address is not five bytes long, or its three-letter suffix is outside the supported sentence set.
    UnsupportedType {
        /// The rejected address, or `"encapsulated sentence"` for an `!` delimiter.
        address: String,
    },
    #[error("proprietary sentence {address}")]
    /// The address token begins with `P` and is proprietary rather than one of the supported standard sentence addresses.
    Proprietary {
        /// The proprietary address token beginning with `P`.
        address: String,
    },
    #[error("malformed field: {0}")]
    /// A typed payload-field parser returned a [`FieldError`].
    MalformedField(#[from] FieldError),
    #[error("invalid input {field}: {reason}")]
    /// A programmatic conversion or GGA-writing input failed validation.
    InvalidInput {
        /// The input area rejected by the conversion or writer, such as `time`, `coordinate`, or `position`.
        field: &'static str,
        /// The static validation or writer-contract message for the rejected input.
        reason: &'static str,
    },
}

#[derive(Debug, Clone, PartialEq)]
/// A decoded NMEA log containing only sentences accepted by [`parse_nmea`].
pub struct NmeaLog {
    /// Accepted sentences in input line order; rejected and blank lines are represented only in parser diagnostics.
    pub sentences: Vec<NmeaSentence>,
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
/// A decoded NMEA log containing sentences accepted by [`parse_messages`] or
/// [`parse_messages_with_options`], including `GNS`, `HDT`, `THS`, `ROT`, and
/// proprietary `$P` passthrough sentences.
pub struct NmeaMessageLog {
    /// Accepted messages in input line order; rejected and blank lines appear only in diagnostics.
    pub messages: Vec<NmeaMessage>,
}

/// Parses one NMEA line into a typed sentence and its non-fatal framing diagnostics.
/// Terminal CR/LF characters are trimmed, the optional checksum is validated before payload decoding, and framing or decoding failures are returned as [`NmeaError`].
pub fn parse_sentence(line: &str) -> Result<Parsed<NmeaSentence>, NmeaError> {
    sentence::parse_framed(sentence::frame_sentence(line)?)
}

/// Parses one NMEA line into an extended [`NmeaMessage`] with default options
/// (decoding `GNS`, `HDT`, `THS`, `ROT`, the eight core sentence types, and
/// passing through proprietary `$P` sentences with talker, fields, and checksum
/// state).
///
/// ```
/// use sidereon_core::nmea::{parse_message, GnsMode, NmeaMessageBody};
///
/// let parsed = parse_message("$GNGNS,,,,,,NNNNNN,00,,,,,*53\r\n").unwrap();
/// let NmeaMessageBody::Gns(gns) = parsed.value.body else {
///     panic!("expected GNS");
/// };
/// assert_eq!(gns.mode_indicator, vec![GnsMode::NoFix; 6]);
/// ```
pub fn parse_message(line: &str) -> Result<Parsed<NmeaMessage>, NmeaError> {
    parse_message_with_options(line, NmeaParseOptions::default())
}

/// Parses one NMEA line into an extended [`NmeaMessage`] using caller-supplied
/// [`NmeaParseOptions`] (controlling proprietary `$P` passthrough and checksum
/// requirement).
pub fn parse_message_with_options(
    line: &str,
    options: NmeaParseOptions,
) -> Result<Parsed<NmeaMessage>, NmeaError> {
    sentence::parse_framed_message(sentence::frame_sentence(line)?, options)
}

/// Parses an LF-delimited byte stream into extended [`NmeaMessage`] records
/// using default [`NmeaParseOptions`].
pub fn parse_messages(input: &[u8]) -> Parsed<NmeaMessageLog> {
    parse_messages_with_options(input, NmeaParseOptions::default())
}

/// Parses UTF-8 NMEA text into extended [`NmeaMessage`] records with the same
/// line handling and diagnostics as [`parse_messages`].
pub fn parse_messages_str(text: &str) -> Parsed<NmeaMessageLog> {
    parse_messages(text.as_bytes())
}

/// Parses an LF-delimited byte stream into extended [`NmeaMessage`] records
/// using caller-supplied [`NmeaParseOptions`].
pub fn parse_messages_with_options(
    input: &[u8],
    options: NmeaParseOptions,
) -> Parsed<NmeaMessageLog> {
    let mut diagnostics = Diagnostics::new();
    let mut messages = Vec::new();
    for (index, line) in input.split(|b| *b == b'\n').enumerate() {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.is_empty() {
            continue;
        }
        let line_number = index + 1;
        match std::str::from_utf8(line) {
            Ok(line) => match parse_message_with_options(line, options) {
                Ok(mut parsed) => {
                    set_diagnostic_lines(&mut parsed.diagnostics, line_number);
                    merge_diagnostics(&mut diagnostics, parsed.diagnostics);
                    messages.push(parsed.value);
                }
                Err(error) => push_error_skip_at_line(&mut diagnostics, error, line_number),
            },
            Err(_) => push_error_skip_at_line(
                &mut diagnostics,
                NmeaError::NotFramed {
                    reason: "non-ASCII byte",
                },
                line_number,
            ),
        }
    }
    Parsed::new(NmeaMessageLog { messages }, diagnostics)
}

/// Parses an LF-delimited byte stream into accepted sentences and line-numbered diagnostics.
/// A trailing CR is removed from each line, blank lines are ignored, invalid UTF-8 and sentence errors become skips, and accepted sentences remain in input order.
pub fn parse_nmea(input: &[u8]) -> Parsed<NmeaLog> {
    let mut diagnostics = Diagnostics::new();
    let mut sentences = Vec::new();
    for (index, line) in input.split(|b| *b == b'\n').enumerate() {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.is_empty() {
            continue;
        }
        let line_number = index + 1;
        match std::str::from_utf8(line) {
            Ok(line) => match parse_sentence(line) {
                Ok(mut parsed) => {
                    set_diagnostic_lines(&mut parsed.diagnostics, line_number);
                    merge_diagnostics(&mut diagnostics, parsed.diagnostics);
                    sentences.push(parsed.value);
                }
                Err(error) => push_error_skip_at_line(&mut diagnostics, error, line_number),
            },
            Err(_) => push_error_skip_at_line(
                &mut diagnostics,
                NmeaError::NotFramed {
                    reason: "non-ASCII byte",
                },
                line_number,
            ),
        }
    }
    Parsed::new(NmeaLog { sentences }, diagnostics)
}

/// Parses UTF-8 NMEA text with the same line handling and diagnostics as [`parse_nmea`].
pub fn parse_nmea_str(text: &str) -> Parsed<NmeaLog> {
    parse_nmea(text.as_bytes())
}

/// Groups the accepted sentences in `log` into completed NMEA epochs.
/// Snapshots closed while pushing sentences are returned in order, followed by the final open snapshot when one remains.
pub fn group_epochs(log: &NmeaLog) -> Vec<EpochSnapshot> {
    let mut accumulator = NmeaAccumulator::new();
    let mut snapshots = Vec::new();
    for sentence in &log.sentences {
        if let Some(snapshot) = accumulator.push(sentence) {
            snapshots.push(snapshot);
        }
    }
    snapshots.extend(accumulator.finish_with_output().snapshots);
    snapshots
}

pub(crate) fn merge_diagnostics(target: &mut Diagnostics, mut source: Diagnostics) {
    target.skips.append(&mut source.skips);
    target.warnings.append(&mut source.warnings);
}

fn push_error_skip_at_line(diagnostics: &mut Diagnostics, error: NmeaError, line: usize) {
    push_error_skip_at(diagnostics, error, RecordRef::at_line(line));
}

pub(crate) fn push_error_skip_at(diagnostics: &mut Diagnostics, error: NmeaError, at: RecordRef) {
    let reason = match error {
        NmeaError::NotFramed {
            reason: "non-ASCII byte",
        } => SkipReason::InconsistentRecord("non-ASCII byte"),
        NmeaError::NotFramed {
            reason: "sentence over length cap",
        } => SkipReason::InconsistentRecord("sentence over length cap"),
        NmeaError::NotFramed {
            reason: "malformed checksum",
        } => SkipReason::InconsistentRecord("malformed checksum"),
        NmeaError::NotFramed {
            reason: "missing checksum",
        } => SkipReason::InconsistentRecord("missing checksum"),
        NmeaError::NotFramed {
            reason: "malformed proprietary talker",
        } => SkipReason::InconsistentRecord("malformed proprietary talker"),
        NmeaError::NotFramed {
            reason: "malformed proprietary field",
        } => SkipReason::InconsistentRecord("malformed proprietary field"),
        NmeaError::NotFramed { .. } => {
            SkipReason::UnknownBlock("no NMEA start delimiter".to_string())
        }
        NmeaError::ChecksumMismatch { .. } => SkipReason::InconsistentRecord("checksum mismatch"),
        NmeaError::UnsupportedType { ref address } if address == "encapsulated sentence" => {
            SkipReason::UnsupportedRecordType("encapsulated sentence")
        }
        NmeaError::UnsupportedType { .. } => {
            SkipReason::UnsupportedRecordType("unsupported sentence type")
        }
        NmeaError::Proprietary { .. } => SkipReason::UnsupportedRecordType("proprietary sentence"),
        NmeaError::MalformedField(error) => SkipReason::MalformedField(error),
        NmeaError::InvalidInput { .. } => SkipReason::InconsistentRecord("invalid input"),
    };
    diagnostics.push_skip(Skip { at, reason });
}

pub(crate) fn set_diagnostic_lines(diagnostics: &mut Diagnostics, line: usize) {
    for skip in &mut diagnostics.skips {
        if skip.at.line.is_none() {
            skip.at.line = Some(line);
        }
    }
    for warning in &mut diagnostics.warnings {
        if warning.at.line.is_none() {
            warning.at.line = Some(line);
        }
    }
}
