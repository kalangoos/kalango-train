//! Text the person approves by reading it has to be what she sees. A character that hides, reorders or overprints
//! others makes the two differ, so such a text is refused, saying where the character is.

use crate::i18n::{tr, trf};

/// The longest line of code shown: past it a line wraps so many times that nobody follows it.
pub const CODE_LINE: usize = 400;
/// A licence has a paragraph per line.
pub const PROSE_LINE: usize = 4000;

/// Nothing is drawn for it, or it changes how what is around it is drawn.
fn hidden(c: char) -> bool {
    (c.is_control() && c != '\n' && c != '\t')
        || matches!(c,
            '\u{ad}' | '\u{34f}' | '\u{61c}' | '\u{115f}' | '\u{1160}' | '\u{17b4}' | '\u{17b5}' | '\u{180b}'..='\u{180f}'
            | '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{2800}' | '\u{3164}'
            | '\u{fe00}'..='\u{fe0f}' | '\u{feff}' | '\u{ffa0}' | '\u{fff0}'..='\u{fffb}'
            | '\u{1bca0}'..='\u{1bca3}' | '\u{1d173}'..='\u{1d17a}' | '\u{e0000}'..='\u{e0fff}')
}

/// Refuses a text that would not be read as it is: a hidden character, or a line longer than `longest`.
pub fn check(text: &str, longest: usize) -> Result<(), String> {
    for (i, line) in text.split('\n').enumerate() {
        if let Some((at, c)) = line.chars().enumerate().find(|(_, c)| hidden(*c)) {
            return Err(trf(
                "Line {line}, column {column}: a hidden character (U+{code}). What you read would not be what is there.",
                &[("line", (i + 1).to_string()), ("column", (at + 1).to_string()), ("code", format!("{:04X}", c as u32))],
            ));
        }
        let n = line.chars().count();
        if n > longest {
            return Err(trf("Line {line} has {n} characters; the longest that can be reviewed has {max}.", &[("line", (i + 1).to_string()), ("n", n.to_string()), ("max", longest.to_string())]));
        }
    }
    Ok(())
}

/// The bytes as the text to review.
pub fn decode(bytes: Vec<u8>) -> Result<String, String> {
    String::from_utf8(bytes).map_err(|e| {
        let at = e.utf8_error().valid_up_to();
        let line = e.as_bytes()[..at].iter().filter(|b| **b == b'\n').count() + 1;
        trf("Line {line} is not valid UTF-8 text.", &[("line", line.to_string())])
    })
}

/// A name on the screen, with what hides in it made visible.
pub fn shown(text: &str) -> String {
    text.chars().map(|c| if hidden(c) || c == '\n' || c == '\t' { '\u{fffd}' } else { c }).collect()
}

/// [`check`] for a name: one line of it, said with the name.
pub fn name(text: &str) -> Result<(), String> {
    if text.contains(['\n', '\t']) || check(text, 200).is_err() {
        return Err(format!("{}: {}", shown(text), tr("the name has a hidden character, or is too long.")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_hides_in_a_text_is_refused_and_located() {
        assert_eq!(check("def f(completions):\n\treturn [1.0]  # ção, 日本\n", CODE_LINE), Ok(()));
        for c in ['\u{202e}', '\u{2066}', '\u{200b}', '\u{200d}', '\u{feff}', '\r', '\u{8}', '\u{1b}', '\u{85}', '\u{2028}', '\u{e0041}', '\u{ad}'] {
            let e = check(&format!("a = 1\nif x:{c} pass\n"), CODE_LINE).unwrap_err();
            assert!(e.contains("Line 2, column 6") && e.contains(&format!("U+{:04X}", c as u32)), "{e}");
            assert!(name(&format!("set{c}")).is_err());
            assert!(!shown(&format!("set{c}")).contains(c));
        }
        assert!(check(&format!("ok\n{}", "x".repeat(CODE_LINE + 1)), CODE_LINE).unwrap_err().contains("Line 2"));
        assert!(decode(b"one\ntwo \xff\n".to_vec()).unwrap_err().contains("Line 2"));
    }
}
