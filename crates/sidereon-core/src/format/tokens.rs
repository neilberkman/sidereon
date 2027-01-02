//! Whitespace-delimited token scanning for free-format records.

/// Scanner over whitespace-delimited tokens in a single line.
#[derive(Debug, Clone)]
pub(crate) struct Tokenizer<'a> {
    remaining: &'a str,
}

impl<'a> Tokenizer<'a> {
    /// Build a tokenizer from a line.
    pub(crate) fn new(line: &'a str) -> Self {
        Self { remaining: line }
    }

    /// Pull the next raw token, if one is available.
    pub(crate) fn next_str(&mut self) -> Option<&'a str> {
        let trimmed = self.remaining.trim_start();
        if trimmed.is_empty() {
            self.remaining = trimmed;
            return None;
        }
        let token_end = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
        let token = &trimmed[..token_end];
        self.remaining = &trimmed[token_end..];
        Some(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_free_format_tokens() {
        let mut tokenizer = Tokenizer::new("1.5  42  G05 rest words");
        assert_eq!(tokenizer.next_str(), Some("1.5"));
        assert_eq!(tokenizer.next_str(), Some("42"));
        assert_eq!(tokenizer.next_str(), Some("G05"));
        assert_eq!(tokenizer.next_str(), Some("rest"));
        assert_eq!(tokenizer.next_str(), Some("words"));
        assert_eq!(tokenizer.next_str(), None);
    }
}
