//! Rust source as tokens, for the tests that read the crate's own source.

#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    Ident(String),
    /// `::`
    PathSep,
    Punct(char),
    /// The text of an ordinary or raw string literal.
    Str(String),
    /// The text of a number, with its suffix.
    Number(String),
    /// Any other literal, or a lifetime.
    Other,
}

#[derive(Debug, Clone)]
pub struct Lexed {
    pub token: Token,
    pub line: usize,
}

pub fn is_ident(lexed: &Lexed, word: &str) -> bool {
    matches!(&lexed.token, Token::Ident(w) if w == word)
}

fn is_ident_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Skip a block comment that opens at `i`; block comments nest.
fn skip_block_comment(chars: &[char], mut i: usize, line: &mut usize) -> usize {
    let mut depth = 0;
    while i < chars.len() {
        if chars[i] == '/' && chars.get(i + 1) == Some(&'*') {
            depth += 1;
            i += 2;
        } else if chars[i] == '*' && chars.get(i + 1) == Some(&'/') {
            depth -= 1;
            i += 2;
            if depth == 0 {
                break;
            }
        } else {
            if chars[i] == '\n' {
                *line += 1;
            }
            i += 1;
        }
    }
    i
}

/// Read a `"..."` string whose opening quote is at `i`: the index past its
/// closing quote, and its text.
fn quoted(chars: &[char], mut i: usize, line: &mut usize) -> (usize, String) {
    let mut text = String::new();
    i += 1;
    while let Some(&c) = chars.get(i) {
        match c {
            '"' => return (i + 1, text),
            '\\' => {
                text.push(c);
                if let Some(&escaped) = chars.get(i + 1) {
                    if escaped == '\n' {
                        *line += 1;
                    }
                    text.push(escaped);
                }
                i += 2;
                continue;
            }
            '\n' => *line += 1,
            _ => {}
        }
        text.push(c);
        i += 1;
    }
    (i, text)
}

/// Read a raw string whose `#`s, or opening quote, start at `i`.
fn raw_string<'a>(chars: &'a [char], mut i: usize, line: &mut usize) -> (usize, &'a [char]) {
    let mut hashes = 0;
    while chars.get(i) == Some(&'#') {
        hashes += 1;
        i += 1;
    }
    i += 1;
    let start = i;
    while i < chars.len() {
        if chars[i] == '"' && (1..=hashes).all(|k| chars.get(i + k) == Some(&'#')) {
            return (i + 1 + hashes, &chars[start..i]);
        }
        if chars[i] == '\n' {
            *line += 1;
        }
        i += 1;
    }
    (i, &[])
}

/// Skip a character literal whose opening quote is at `i`.
fn skip_char_literal(chars: &[char], mut i: usize) -> usize {
    let escaped = chars.get(i + 1) == Some(&'\\');
    i += if escaped { 3 } else { 2 };
    while chars.get(i).is_some_and(|&c| c != '\'') {
        i += 1;
    }
    i + 1
}

/// Split Rust source into tokens, dropping whitespace and comments.
pub fn lex(source: &str) -> Vec<Lexed> {
    let chars: Vec<char> = source.chars().collect();
    let at = |i: usize| chars.get(i).copied();
    let mut tokens = Vec::new();
    let mut line = 1;
    let mut i = 0;
    while let Some(c) = at(i) {
        let start_line = line;
        let token = if c == '\n' {
            line += 1;
            i += 1;
            None
        } else if c.is_whitespace() {
            i += 1;
            None
        } else if c == '/' && at(i + 1) == Some('/') {
            while at(i).is_some_and(|c| c != '\n') {
                i += 1;
            }
            None
        } else if c == '/' && at(i + 1) == Some('*') {
            i = skip_block_comment(&chars, i, &mut line);
            None
        } else if c == '"' {
            let (end, text) = quoted(&chars, i, &mut line);
            i = end;
            Some(Token::Str(text))
        } else if c == '\'' {
            if at(i + 1) == Some('\\') || at(i + 2) == Some('\'') {
                i = skip_char_literal(&chars, i);
            } else {
                // A lifetime or a loop label.
                i += 1;
                while at(i).is_some_and(is_ident_char) {
                    i += 1;
                }
            }
            Some(Token::Other)
        } else if c.is_alphabetic() || c == '_' {
            let start = i;
            while at(i).is_some_and(is_ident_char) {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            let next = at(i);
            match word.as_str() {
                "r" if next == Some('#')
                    && at(i + 1).is_some_and(|c| c.is_alphabetic() || c == '_') =>
                {
                    // A raw identifier.
                    i += 1;
                    let start = i;
                    while at(i).is_some_and(is_ident_char) {
                        i += 1;
                    }
                    Some(Token::Ident(chars[start..i].iter().collect()))
                }
                "r" | "br" | "cr" if matches!(next, Some('"' | '#')) => {
                    let (end, text) = raw_string(&chars, i, &mut line);
                    i = end;
                    if word == "r" {
                        Some(Token::Str(text.iter().collect()))
                    } else {
                        Some(Token::Other)
                    }
                }
                "b" | "c" if next == Some('"') => {
                    i = quoted(&chars, i, &mut line).0;
                    Some(Token::Other)
                }
                "b" if next == Some('\'') => {
                    i = skip_char_literal(&chars, i);
                    Some(Token::Other)
                }
                _ => Some(Token::Ident(word)),
            }
        } else if c.is_ascii_digit() {
            let start = i;
            while at(i).is_some_and(is_ident_char)
                || (at(i) == Some('.')
                    && at(i + 1).is_some_and(|c| c.is_ascii_digit())
                    && !chars[start..i].contains(&'.'))
                || (matches!(at(i), Some('+' | '-'))
                    && matches!(at(i - 1), Some('e' | 'E'))
                    && !matches!(at(start + 1), Some('x')))
            {
                i += 1;
            }
            Some(Token::Number(chars[start..i].iter().collect()))
        } else if c == ':' && at(i + 1) == Some(':') {
            i += 2;
            Some(Token::PathSep)
        } else {
            i += 1;
            Some(Token::Punct(c))
        };
        if let Some(token) = token {
            tokens.push(Lexed {
                token,
                line: start_line,
            });
        }
    }
    tokens
}

/// The index of the bracket that closes the one at `open`.
pub fn group_end(tokens: &[Lexed], open: usize) -> usize {
    let mut depth = 0;
    for (i, lexed) in tokens.iter().enumerate().skip(open) {
        match lexed.token {
            Token::Punct('(' | '[' | '{') => depth += 1,
            Token::Punct(')' | ']' | '}') => {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
            }
            _ => {}
        }
    }
    tokens.len()
}

/// Keywords that start an item, as opposed to a statement, field or arm.
const ITEM_KEYWORDS: &[&str] = &[
    "async",
    "const",
    "enum",
    "extern",
    "fn",
    "impl",
    "macro_rules",
    "mod",
    "static",
    "struct",
    "trait",
    "type",
    "union",
    "unsafe",
    "use",
];

/// The index past the item, statement, field, variant or match arm that starts
/// at `start`, after its attributes. It never runs past the group it is in.
///
/// An item (`mod`, `fn`, `use`, `impl`, ...) ends with its `;` or its braced
/// body, a `let` statement with its `;`. Anything else ends with its `;`, its
/// `,`, or a braced body that the expression does not go on from.
pub fn item_end(tokens: &[Lexed], start: usize) -> usize {
    let mut first = start;
    if tokens
        .get(first)
        .is_some_and(|lexed| is_ident(lexed, "pub"))
    {
        first += 1;
        if tokens.get(first).map(|lexed| &lexed.token) == Some(&Token::Punct('(')) {
            first = group_end(tokens, first) + 1;
        }
    }
    let is_item = tokens.get(first).is_some_and(|lexed| {
        matches!(&lexed.token, Token::Ident(word) if ITEM_KEYWORDS.contains(&word.as_str()))
    });
    let is_let = tokens
        .get(first)
        .is_some_and(|lexed| is_ident(lexed, "let"));
    let mut depth = 0_usize;
    for (i, lexed) in tokens.iter().enumerate().skip(first) {
        match lexed.token {
            Token::Punct('(' | '[' | '{') => depth += 1,
            Token::Punct(close @ (')' | ']' | '}')) => {
                if depth == 0 {
                    return i;
                }
                depth -= 1;
                if depth > 0 || close != '}' || is_let {
                    continue;
                }
                let next = tokens.get(i + 1);
                match next.map(|lexed| &lexed.token) {
                    _ if is_item => return i + 1,
                    Some(Token::Punct(';' | ',')) => return i + 2,
                    Some(Token::Punct('.' | '?' | '=')) => {}
                    _ if next.is_some_and(|lexed| is_ident(lexed, "else")) => {}
                    _ => return i + 1,
                }
            }
            Token::Punct(';') if depth == 0 => return i + 1,
            Token::Punct(',') if depth == 0 && !is_item && !is_let => return i + 1,
            _ => {}
        }
    }
    tokens.len()
}
