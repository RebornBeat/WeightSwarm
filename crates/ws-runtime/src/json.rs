//! Constrained decoding: only let the model emit text that can still become
//! valid JSON. A character-level pushdown validator tracks what may come
//! next; a token is allowed when all its characters are accepted from the
//! current state, and generation ends when the top-level value is complete.

/// Where a value, string or number currently stands.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Num {
    /// after `-`
    Minus,
    /// after a leading `0`
    Zero,
    Int,
    /// after `.`
    Dot,
    Frac,
    /// after `e`/`E`
    E,
    /// after the exponent sign
    ESign,
    Exp,
}

impl Num {
    fn complete(&self) -> bool {
        matches!(self, Num::Zero | Num::Int | Num::Frac | Num::Exp)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Frame {
    /// An object, expecting its next piece.
    Obj(ObjExpect),
    /// An array, expecting its next piece.
    Arr(ArrExpect),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjExpect {
    KeyOrEnd,
    Key,
    Colon,
    Value,
    CommaOrEnd,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArrExpect {
    ValueOrEnd,
    Value,
    CommaOrEnd,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Lex {
    /// Between tokens.
    None,
    /// Inside a string; `key` marks object keys; `esc` an unfinished escape; `hex` remaining \u digits.
    Str {
        key: bool,
        esc: bool,
        hex: u8,
    },
    Num(Num),
    /// Remaining characters of `true`/`false`/`null`.
    Lit(&'static str),
}

#[derive(Clone, Debug)]
pub struct JsonState {
    stack: Vec<Frame>,
    lex: Lex,
    started: bool,
    done: bool,
    /// Require the top-level value to be an object or array.
    container_only: bool,
}

impl JsonState {
    /// A validator for a top-level object or array (what "JSON mode" asks for).
    pub fn object_or_array() -> JsonState {
        JsonState {
            stack: Vec::new(),
            lex: Lex::None,
            started: false,
            done: false,
            container_only: true,
        }
    }

    /// A validator for any top-level JSON value.
    pub fn any_value() -> JsonState {
        JsonState {
            container_only: false,
            ..JsonState::object_or_array()
        }
    }

    /// The top-level value is complete (only whitespace may follow).
    pub fn is_complete(&self) -> bool {
        self.done && self.lex == Lex::None
    }

    fn value_done(&mut self) {
        match self.stack.last_mut() {
            None => self.done = true,
            Some(Frame::Obj(e)) => *e = ObjExpect::CommaOrEnd,
            Some(Frame::Arr(e)) => *e = ArrExpect::CommaOrEnd,
        }
    }

    /// Whether a value may start here.
    fn value_allowed(&self) -> bool {
        match self.stack.last() {
            None => !self.started,
            Some(Frame::Obj(ObjExpect::Value)) => true,
            Some(Frame::Arr(ArrExpect::ValueOrEnd | ArrExpect::Value)) => true,
            _ => false,
        }
    }

    fn start_value(&mut self, c: char) -> bool {
        if !self.value_allowed() {
            return false;
        }
        let top = self.stack.is_empty();
        if top && self.container_only && !matches!(c, '{' | '[') {
            return false;
        }
        if top {
            self.started = true;
        }
        match c {
            '{' => self.stack.push(Frame::Obj(ObjExpect::KeyOrEnd)),
            '[' => self.stack.push(Frame::Arr(ArrExpect::ValueOrEnd)),
            '"' => {
                self.lex = Lex::Str {
                    key: false,
                    esc: false,
                    hex: 0,
                }
            }
            '-' => self.lex = Lex::Num(Num::Minus),
            '0' => self.lex = Lex::Num(Num::Zero),
            '1'..='9' => self.lex = Lex::Num(Num::Int),
            't' => self.lex = Lex::Lit("rue"),
            'f' => self.lex = Lex::Lit("alse"),
            'n' => self.lex = Lex::Lit("ull"),
            _ => return false,
        }
        true
    }

    /// Feeds one character; `false` means the text can no longer become valid JSON.
    pub fn push(&mut self, c: char) -> bool {
        match self.lex.clone() {
            Lex::Str { key, esc, hex } => {
                if hex > 0 {
                    if !c.is_ascii_hexdigit() {
                        return false;
                    }
                    self.lex = Lex::Str {
                        key,
                        esc: false,
                        hex: hex - 1,
                    };
                } else if esc {
                    match c {
                        '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' => {
                            self.lex = Lex::Str {
                                key,
                                esc: false,
                                hex: 0,
                            }
                        }
                        'u' => {
                            self.lex = Lex::Str {
                                key,
                                esc: false,
                                hex: 4,
                            }
                        }
                        _ => return false,
                    }
                } else {
                    match c {
                        '"' => {
                            self.lex = Lex::None;
                            if key {
                                if let Some(Frame::Obj(e)) = self.stack.last_mut() {
                                    *e = ObjExpect::Colon;
                                }
                            } else {
                                self.value_done();
                            }
                        }
                        '\\' => {
                            self.lex = Lex::Str {
                                key,
                                esc: true,
                                hex: 0,
                            }
                        }
                        c if (c as u32) < 0x20 => return false, // raw control characters are not allowed in strings
                        _ => {}
                    }
                }
                true
            }
            Lex::Lit(rest) => {
                let mut it = rest.chars();
                if it.next() != Some(c) {
                    return false;
                }
                let tail = it.as_str();
                if tail.is_empty() {
                    self.lex = Lex::None;
                    self.value_done();
                } else {
                    // `rest` is always a suffix of a static literal, so re-slicing it stays 'static
                    self.lex = Lex::Lit(&rest[c.len_utf8()..]);
                }
                true
            }
            Lex::Num(n) => {
                let next = match (&n, c) {
                    (Num::Minus, '0') => Some(Num::Zero),
                    (Num::Minus, '1'..='9') => Some(Num::Int),
                    (Num::Int, '0'..='9') => Some(Num::Int),
                    (Num::Zero | Num::Int, '.') => Some(Num::Dot),
                    (Num::Dot, '0'..='9') => Some(Num::Frac),
                    (Num::Frac, '0'..='9') => Some(Num::Frac),
                    (Num::Zero | Num::Int | Num::Frac, 'e' | 'E') => Some(Num::E),
                    (Num::E, '+' | '-') => Some(Num::ESign),
                    (Num::E | Num::ESign, '0'..='9') => Some(Num::Exp),
                    (Num::Exp, '0'..='9') => Some(Num::Exp),
                    _ => None,
                };
                match next {
                    Some(m) => {
                        self.lex = Lex::Num(m);
                        true
                    }
                    None if n.complete() => {
                        // the number ended; this character belongs to what follows
                        self.lex = Lex::None;
                        self.value_done();
                        self.push(c)
                    }
                    None => false,
                }
            }
            Lex::None => {
                if matches!(c, ' ' | '\t' | '\n' | '\r') {
                    return true;
                }
                if self.done {
                    return false; // nothing but whitespace after the top-level value
                }
                match (self.stack.last().cloned(), c) {
                    (Some(Frame::Obj(ObjExpect::KeyOrEnd | ObjExpect::Key)), '"') => {
                        self.lex = Lex::Str {
                            key: true,
                            esc: false,
                            hex: 0,
                        };
                        true
                    }
                    (Some(Frame::Obj(ObjExpect::KeyOrEnd)), '}')
                    | (Some(Frame::Obj(ObjExpect::CommaOrEnd)), '}') => {
                        self.stack.pop();
                        self.value_done();
                        true
                    }
                    (Some(Frame::Obj(ObjExpect::Colon)), ':') => {
                        self.stack.pop();
                        self.stack.push(Frame::Obj(ObjExpect::Value));
                        true
                    }
                    (Some(Frame::Obj(ObjExpect::CommaOrEnd)), ',') => {
                        self.stack.pop();
                        self.stack.push(Frame::Obj(ObjExpect::Key));
                        true
                    }
                    (Some(Frame::Arr(ArrExpect::ValueOrEnd)), ']')
                    | (Some(Frame::Arr(ArrExpect::CommaOrEnd)), ']') => {
                        self.stack.pop();
                        self.value_done();
                        true
                    }
                    (Some(Frame::Arr(ArrExpect::CommaOrEnd)), ',') => {
                        self.stack.pop();
                        self.stack.push(Frame::Arr(ArrExpect::Value));
                        true
                    }
                    _ => self.start_value(c),
                }
            }
        }
    }

    /// Whether every character of `s` is accepted from this state (the state is not changed).
    pub fn accepts(&self, s: &str) -> bool {
        let mut t = self.clone();
        s.chars().all(|c| t.push(c))
    }

    /// Advances over `s`; returns false if it is not accepted.
    pub fn advance(&mut self, s: &str) -> bool {
        s.chars().all(|c| self.push(c))
    }
}

/// A decoding constraint: which tokens may come next, and when the output is complete.
pub trait Constraint: Send {
    fn allows(&self, token: u32) -> bool;
    fn advance(&mut self, token: u32);
    /// The output is a complete value; generation should stop.
    fn finished(&self) -> bool;
}

/// JSON-mode constraint over a vocabulary of token texts (`None` for tokens
/// that are not valid standalone text, such as partial UTF-8 sequences).
pub struct JsonConstraint {
    state: JsonState,
    texts: std::sync::Arc<Vec<Option<String>>>,
}

impl JsonConstraint {
    pub fn new(texts: std::sync::Arc<Vec<Option<String>>>, container_only: bool) -> JsonConstraint {
        JsonConstraint {
            state: if container_only {
                JsonState::object_or_array()
            } else {
                JsonState::any_value()
            },
            texts,
        }
    }
}

impl Constraint for JsonConstraint {
    fn allows(&self, token: u32) -> bool {
        match self.texts.get(token as usize) {
            Some(Some(t)) if !t.is_empty() => self.state.accepts(t),
            _ => false,
        }
    }
    fn advance(&mut self, token: u32) {
        if let Some(Some(t)) = self.texts.get(token as usize) {
            self.state.advance(t);
        }
    }
    fn finished(&self) -> bool {
        self.state.is_complete()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full(s: &str) -> bool {
        let mut st = JsonState::object_or_array();
        st.advance(s) && st.is_complete()
    }

    #[test]
    fn valid_documents_are_accepted_and_complete() {
        for s in [
            r#"{}"#,
            r#"[]"#,
            r#"{"a":1}"#,
            r#" { "a" : [1, 2.5, -3e+10, true, false, null, "x\n\u00e9\"y"] , "b" : {"c":{}} } "#,
            "[0,-0,0.5,1E5,12]",
            r#"[[],[[]],{}]"#,
        ] {
            assert!(full(s), "{s}");
        }
    }

    #[test]
    fn invalid_documents_are_refused_as_early_as_possible() {
        for s in [
            r#"{"a":}"#,
            r#"{a:1}"#,
            "[1,]",
            r#"{"a":1,}"#,
            "[01]",
            "[1.]",
            "[.5]",
            "[1e]",
            "[+1]",
            r#"["a\q"]"#,
            "[tru]",
            "[nul]",
            "{\"a\" 1}",
            "}",
            "]",
            "1",
            "\"x\"",
            "[1 2]",
            r#"{"a":1}{"#,
            "{\"a\":\"\u{1}\"}",
        ] {
            assert!(!full(s), "{s:?} must not be a complete valid document");
        }
        // refused at the offending character, not at the end
        let mut st = JsonState::object_or_array();
        assert!(st.advance("{\"a\":") && !st.push('}'));
        let mut st = JsonState::object_or_array();
        assert!(st.advance("[1") && st.push(',') && !st.push(','));
    }

    #[test]
    fn it_agrees_with_serde_json_on_thousands_of_random_strings() {
        let alphabet: Vec<char> = "{}[]\",:0123456789.-+eE tfnrual\\\n".chars().collect();
        let mut s = 0x1234_5678u64;
        let mut next = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as usize
        };
        let (mut valid_seen, mut total) = (0, 0);
        // structured random documents (mostly valid) and random mutations of them (mostly invalid)
        for i in 0..6000 {
            let text = if i % 2 == 0 {
                let n = 1 + next() % 12;
                (0..n)
                    .map(|_| alphabet[next() % alphabet.len()])
                    .collect::<String>()
            } else {
                let base = [
                    r#"{"k":[1,2,{"z":null}],"s":"a\tb"}"#,
                    r#"[true,false,-1.5e3,"x",{}]"#,
                    r#"{"a":{"b":{"c":[]}}}"#,
                ][next() % 3];
                let mut cs: Vec<char> = base.chars().collect();
                for _ in 0..(next() % 3) {
                    let at = next() % cs.len();
                    match next() % 3 {
                        0 => cs[at] = alphabet[next() % alphabet.len()],
                        1 => {
                            cs.remove(at);
                        }
                        _ => cs.insert(at, alphabet[next() % alphabet.len()]),
                    }
                    if cs.is_empty() {
                        cs.push('{');
                    }
                }
                cs.into_iter().collect()
            };
            let want = serde_json::from_str::<serde_json::Value>(&text)
                .is_ok_and(|v| v.is_object() || v.is_array());
            let got = full(&text);
            assert_eq!(got, want, "disagreement on {text:?}");
            total += 1;
            valid_seen += want as usize;
        }
        assert!(
            valid_seen > 1000 && valid_seen < total,
            "the corpus must mix valid and invalid ({valid_seen}/{total})"
        );
    }

    #[test]
    fn prefixes_of_valid_documents_are_accepted_and_incomplete_until_the_end() {
        let doc = r#"{"name":"x","list":[1,2,{"k":[true,null]}],"n":-12.5e-3}"#;
        let chars: Vec<char> = doc.chars().collect();
        for cut in 1..chars.len() {
            let p: String = chars[..cut].iter().collect();
            let mut st = JsonState::object_or_array();
            assert!(st.advance(&p), "prefix {p:?}");
            assert!(!st.is_complete(), "{p:?}");
        }
        assert!(full(doc));
    }

    #[test]
    fn token_level_checks_do_not_disturb_the_state() {
        let st = {
            let mut s = JsonState::object_or_array();
            s.advance("{\"a\":");
            s
        };
        assert!(
            st.accepts("12,") && st.accepts("[1,2") && st.accepts("\"x\"") && st.accepts(" true")
        );
        assert!(!st.accepts("}") && !st.accepts(",") && !st.accepts("x"));
        assert!(
            st.accepts("1}"),
            "a number can be followed directly by the closing brace"
        );
        assert!(!st.is_complete());
        assert!(
            JsonState::any_value().accepts("42") && !JsonState::object_or_array().accepts("42")
        );
    }

    #[test]
    fn the_constraint_allows_only_tokens_that_keep_the_text_valid() {
        let texts: Vec<Option<String>> = ["{", "}", "\"a\"", ":", "1", ",", "[", "]", "<0xE6>", ""]
            .iter()
            .map(|t| {
                if t.starts_with("<0x") || t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                }
            })
            .collect();
        let mut c = JsonConstraint::new(std::sync::Arc::new(texts), true);
        let allowed = |c: &JsonConstraint| (0..10u32).filter(|t| c.allows(*t)).collect::<Vec<_>>();
        assert_eq!(
            allowed(&c),
            vec![0, 6],
            "only an opening brace or bracket can start the document"
        );
        c.advance(0);
        assert_eq!(allowed(&c), vec![1, 2], "a key or the closing brace");
        c.advance(2);
        assert_eq!(allowed(&c), vec![3]);
        c.advance(3);
        c.advance(4);
        assert!(!c.finished());
        assert_eq!(
            allowed(&c),
            vec![1, 4, 5],
            "the number may continue (another digit), or a comma or the closing brace may follow"
        );
        c.advance(1);
        assert!(c.finished());
        assert!(
            allowed(&c).is_empty(),
            "nothing may follow a finished document"
        );
        assert!(!c.allows(99) && !c.allows(8));
    }
}
