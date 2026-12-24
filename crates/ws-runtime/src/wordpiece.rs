//! Tokenizers of text-embedding models: WordPiece (BERT and its many descendants) and Unigram (XLM-R, multilingual E5, BGE-M3),
//! with the normalisation, splitting and special-token rules their `tokenizer.json` spells out. Byte-level BPE (RoBERTa) goes
//! to [`crate::Tokenizer`]. A rule this reader does not know is an error, not a guess.

use std::collections::HashMap;

use base64::Engine as _;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};
use unicode_segmentation::UnicodeSegmentation;

use crate::{Error, Result};

fn bad(m: impl std::fmt::Display) -> Error {
    Error::Config(format!("tokenizer.json: {m}"))
}

#[derive(Clone, Debug)]
enum Norm {
    Bert {
        clean: bool,
        chinese: bool,
        accents: bool,
        lower: bool,
    },
    Nfc,
    Nfd,
    Nfkc,
    Nfkd,
    Lowercase,
    StripAccents,
    Strip(bool, bool),
    Prepend(String),
    Replace(String, String),
    Runs(String),
    Precompiled(Charsmap),
}

/// SentencePiece's compiled character map: a double-array trie from byte strings to offsets of NUL-terminated replacements.
#[derive(Clone, Debug)]
struct Charsmap {
    trie: Vec<u32>,
    text: Vec<u8>,
}

impl Charsmap {
    fn parse(b64: &str) -> Result<Charsmap> {
        let b = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .map_err(|e| bad(format!("character map: {e}")))?;
        let n = b
            .get(..4)
            .map(|h| u32::from_le_bytes([h[0], h[1], h[2], h[3]]) as usize)
            .filter(|n| n.is_multiple_of(4) && *n <= b.len() - 4)
            .ok_or_else(|| bad("the character map is truncated"))?;
        Ok(Charsmap {
            trie: b[4..4 + n]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            text: b[4 + n..].to_vec(),
        })
    }

    /// The replacement of the shortest prefix of `s` the map knows.
    fn lookup(&self, s: &str) -> Option<&str> {
        let offset = |u: u32| ((u >> 10) << ((u & (1 << 9)) >> 6)) as usize;
        let mut at = offset(*self.trie.first()?);
        for c in s.bytes().take_while(|c| *c != 0) {
            at ^= c as usize;
            let unit = *self.trie.get(at)?;
            if unit & 0x8000_00FF != c as u32 {
                return None;
            }
            at ^= offset(unit);
            if unit >> 8 & 1 == 1 {
                let from = (*self.trie.get(at)? & 0x7FFF_FFFF) as usize;
                let rest = self.text.get(from..)?;
                let end = rest.iter().position(|b| *b == 0).unwrap_or(rest.len());
                return std::str::from_utf8(&rest[..end]).ok();
            }
        }
        None
    }

    fn apply(&self, s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for g in s.graphemes(true) {
            if g.len() < 6
                && let Some(r) = self.lookup(g)
            {
                out.push_str(r);
                continue;
            }
            for (i, c) in g.char_indices() {
                let one = &g[i..i + c.len_utf8()];
                out.push_str(self.lookup(one).unwrap_or(one));
            }
        }
        out
    }
}

fn is_chinese(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F
        | 0x2B920..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

fn is_punctuation(c: char) -> bool {
    c.is_ascii_punctuation() || c.general_category_group() == GeneralCategoryGroup::Punctuation
}

fn without_accents(s: &str) -> String {
    s.nfd()
        .filter(|c| c.general_category() != GeneralCategory::NonspacingMark)
        .collect()
}

impl Norm {
    fn parse(v: &Value, out: &mut Vec<Norm>) -> Result<()> {
        let flag = |k: &str, d: bool| v.get(k).and_then(Value::as_bool).unwrap_or(d);
        let text = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
        out.push(match v.get("type").and_then(Value::as_str) {
            None => return Ok(()),
            Some("Sequence") => {
                for n in v
                    .get("normalizers")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    Norm::parse(n, out)?;
                }
                return Ok(());
            }
            Some("BertNormalizer") => {
                let lower = flag("lowercase", true);
                Norm::Bert {
                    clean: flag("clean_text", true),
                    chinese: flag("handle_chinese_chars", true),
                    accents: flag("strip_accents", lower),
                    lower,
                }
            }
            Some("NFC") => Norm::Nfc,
            Some("NFD") => Norm::Nfd,
            Some("NFKC") => Norm::Nfkc,
            Some("NFKD") => Norm::Nfkd,
            Some("Lowercase") => Norm::Lowercase,
            Some("StripAccents") => Norm::StripAccents,
            Some("Strip") => Norm::Strip(flag("strip_left", true), flag("strip_right", true)),
            Some("Prepend") => Norm::Prepend(text("prepend").unwrap_or_default()),
            Some("Precompiled") => Norm::Precompiled(Charsmap::parse(
                &text("precompiled_charsmap").unwrap_or_default(),
            )?),
            Some("Replace") => {
                let to = text("content").unwrap_or_default();
                match v.get("pattern") {
                    Some(p) if p.get("String").is_some() => {
                        Norm::Replace(p["String"].as_str().unwrap_or_default().into(), to)
                    }
                    // the one regular expression the exporters write: runs of spaces become one
                    Some(p) if p.get("Regex").and_then(Value::as_str) == Some(" {2,}") => {
                        Norm::Runs(to)
                    }
                    p => return Err(bad(format!("unsupported Replace pattern {p:?}"))),
                }
            }
            Some(t) => return Err(bad(format!("unsupported normalizer {t}"))),
        });
        Ok(())
    }

    fn apply(&self, s: String) -> String {
        match self {
            Norm::Bert {
                clean,
                chinese,
                accents,
                lower,
            } => {
                let mut o = String::with_capacity(s.len());
                for c in s.chars() {
                    if *clean {
                        let space = matches!(c, '\t' | '\n' | '\r') || c.is_whitespace();
                        let control = c.general_category_group() == GeneralCategoryGroup::Other;
                        if c == '\0' || c == '\u{fffd}' || (control && !space) {
                            continue;
                        }
                        if space {
                            o.push(' ');
                            continue;
                        }
                    }
                    if *chinese && is_chinese(c) {
                        o.extend([' ', c, ' ']);
                    } else {
                        o.push(c);
                    }
                }
                let o = if *accents { without_accents(&o) } else { o };
                if *lower { lowercase(&o) } else { o }
            }
            Norm::Nfc => s.nfc().collect(),
            Norm::Nfd => s.nfd().collect(),
            Norm::Nfkc => s.nfkc().collect(),
            Norm::Nfkd => s.nfkd().collect(),
            Norm::Lowercase => lowercase(&s),
            Norm::StripAccents => s
                .chars()
                .filter(|c| c.general_category_group() != GeneralCategoryGroup::Mark)
                .collect(),
            Norm::Strip(l, r) => {
                let t = if *l { s.trim_start() } else { &s };
                (if *r { t.trim_end() } else { t }).to_string()
            }
            Norm::Prepend(p) if !s.is_empty() => p.clone() + &s,
            Norm::Prepend(_) => s,
            Norm::Replace(a, b) if !a.is_empty() => s.replace(a, b),
            Norm::Replace(..) => s,
            Norm::Runs(to) => {
                let (mut o, mut run) = (String::with_capacity(s.len()), 0);
                for c in s.chars().chain(['\0']) {
                    if c == ' ' {
                        run += 1;
                        continue;
                    }
                    match run {
                        0 => {}
                        1 => o.push(' '),
                        _ => o.push_str(to),
                    }
                    run = 0;
                    o.push(c);
                }
                o.pop(); // the terminator
                o
            }
            Norm::Precompiled(m) => m.apply(&s),
        }
    }
}

/// Character by character, as the reference does (no context rule for a final sigma).
fn lowercase(s: &str) -> String {
    s.chars().flat_map(char::to_lowercase).collect()
}

#[derive(Clone, Debug)]
enum Pre {
    /// Whitespace separates; every punctuation character stands alone.
    Bert,
    WhitespaceSplit,
    Metaspace {
        mark: char,
        /// Whether words that do not start with the mark get one: always, or only at the start of the text.
        always: bool,
        first: bool,
        split: bool,
    },
}

impl Pre {
    fn parse(v: &Value, out: &mut Vec<Pre>) -> Result<()> {
        out.push(match v.get("type").and_then(Value::as_str) {
            None => return Ok(()),
            Some("Sequence") => {
                for p in v
                    .get("pretokenizers")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    Pre::parse(p, out)?;
                }
                return Ok(());
            }
            Some("BertPreTokenizer") => Pre::Bert,
            Some("WhitespaceSplit") => Pre::WhitespaceSplit,
            Some("Metaspace") => {
                let scheme = v.get("prepend_scheme").and_then(Value::as_str).unwrap_or(
                    if v.get("add_prefix_space").and_then(Value::as_bool) == Some(false) {
                        "never"
                    } else {
                        "always"
                    },
                );
                Pre::Metaspace {
                    mark: v
                        .get("replacement")
                        .and_then(Value::as_str)
                        .and_then(|s| s.chars().next())
                        .unwrap_or('▁'),
                    always: scheme == "always",
                    first: scheme == "first",
                    split: v.get("split").and_then(Value::as_bool).unwrap_or(true),
                }
            }
            Some(t) => return Err(bad(format!("unsupported pre-tokenizer {t}"))),
        });
        Ok(())
    }

    fn apply(&self, pieces: Vec<String>, at_start: bool) -> Vec<String> {
        let mut out = Vec::new();
        for (i, p) in pieces.iter().enumerate() {
            match self {
                Pre::Bert => {
                    for w in p.split_whitespace() {
                        let mut from = 0;
                        for (i, c) in w.char_indices().filter(|(_, c)| is_punctuation(*c)) {
                            if i > from {
                                out.push(w[from..i].to_string());
                            }
                            out.push(c.to_string());
                            from = i + c.len_utf8();
                        }
                        if from < w.len() {
                            out.push(w[from..].to_string());
                        }
                    }
                }
                Pre::WhitespaceSplit => out.extend(p.split_whitespace().map(str::to_string)),
                Pre::Metaspace {
                    mark,
                    always,
                    first,
                    split,
                } => {
                    let mut t = p.replace(' ', &mark.to_string());
                    if (*always || (*first && at_start && i == 0)) && !t.starts_with(*mark) {
                        t.insert(0, *mark);
                    }
                    if !*split {
                        out.push(t);
                        continue;
                    }
                    let mut from = 0;
                    for (i, _) in t.char_indices().filter(|(i, c)| *i > 0 && c == mark) {
                        out.push(t[from..i].to_string());
                        from = i;
                    }
                    out.push(t[from..].to_string());
                }
            }
        }
        out.retain(|p| !p.is_empty());
        out
    }
}

enum Model {
    WordPiece {
        vocab: HashMap<String, u32>,
        unk: u32,
        prefix: String,
        longest_word: usize,
    },
    Unigram {
        vocab: HashMap<String, (u32, f64)>,
        unk: Option<u32>,
        unk_score: f64,
        longest_piece: usize,
    },
    Bpe(Box<crate::Tokenizer>),
}

pub struct TextTokenizer {
    norms: Vec<Norm>,
    pres: Vec<Pre>,
    model: Model,
    /// Literal strings recognised in the text before anything else, longest first.
    added: Vec<(String, u32)>,
    before: Vec<u32>,
    after: Vec<u32>,
}

impl TextTokenizer {
    pub fn from_hf_json(text: &str) -> Result<TextTokenizer> {
        let v: Value = serde_json::from_str(text).map_err(bad)?;
        let m = v.get("model").ok_or_else(|| bad("no model"))?;
        let id = |x: &Value| x.as_u64().and_then(|n| u32::try_from(n).ok());
        let model = match m.get("type").and_then(Value::as_str) {
            Some("WordPiece") => {
                let vocab: HashMap<String, u32> = m
                    .get("vocab")
                    .and_then(Value::as_object)
                    .ok_or_else(|| bad("no vocabulary"))?
                    .iter()
                    .filter_map(|(k, i)| Some((k.clone(), id(i)?)))
                    .collect();
                let unk = m
                    .get("unk_token")
                    .and_then(Value::as_str)
                    .unwrap_or("[UNK]");
                Model::WordPiece {
                    unk: *vocab
                        .get(unk)
                        .ok_or_else(|| bad("the unknown token is not in the vocabulary"))?,
                    prefix: m
                        .get("continuing_subword_prefix")
                        .and_then(Value::as_str)
                        .unwrap_or("##")
                        .into(),
                    longest_word: m
                        .get("max_input_chars_per_word")
                        .and_then(Value::as_u64)
                        .unwrap_or(100) as usize,
                    vocab,
                }
            }
            Some("Unigram") => {
                let list = m
                    .get("vocab")
                    .and_then(Value::as_array)
                    .ok_or_else(|| bad("no vocabulary"))?;
                let mut vocab = HashMap::with_capacity(list.len());
                let mut lowest = f64::INFINITY;
                for (i, e) in list.iter().enumerate() {
                    let (Some(p), Some(s)) = (
                        e.get(0).and_then(Value::as_str),
                        e.get(1).and_then(Value::as_f64),
                    ) else {
                        return Err(bad(format!("vocabulary entry {i} is not a pair")));
                    };
                    lowest = lowest.min(s);
                    vocab.insert(p.to_string(), (i as u32, s));
                }
                Model::Unigram {
                    unk: m.get("unk_id").and_then(id),
                    unk_score: lowest - 10.0,
                    longest_piece: vocab.keys().map(|k| k.chars().count()).max().unwrap_or(0),
                    vocab,
                }
            }
            _ => Model::Bpe(Box::new(crate::Tokenizer::from_hf_json(text)?)),
        };
        let bpe = matches!(model, Model::Bpe(_));
        let (mut norms, mut pres) = (Vec::new(), Vec::new());
        if !bpe {
            Norm::parse(v.get("normalizer").unwrap_or(&Value::Null), &mut norms)?;
            Pre::parse(v.get("pre_tokenizer").unwrap_or(&Value::Null), &mut pres)?;
        }
        let mut added: Vec<(String, u32)> = v
            .get("added_tokens")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|t| Some((t.get("content")?.as_str()?.to_string(), id(t.get("id")?)?)))
            .filter(|(s, _)| !s.is_empty())
            .collect();
        added.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let (before, after) = surround(v.get("post_processor").unwrap_or(&Value::Null))?;
        Ok(TextTokenizer {
            norms,
            pres,
            model,
            added,
            before,
            after,
        })
    }

    /// `text` with the special tokens around it, cut to at most `max` tokens (the closing ones are kept).
    pub fn encode(&self, text: &str, max: usize) -> Vec<u32> {
        let mut ids = self.encode_plain(text);
        ids.truncate(max.saturating_sub(self.before.len() + self.after.len()));
        let mut out = self.before.clone();
        out.extend(ids);
        out.extend(&self.after);
        out
    }

    fn encode_plain(&self, text: &str) -> Vec<u32> {
        if let Model::Bpe(t) = &self.model {
            return t.encode(text);
        }
        let (mut out, mut from, mut i) = (Vec::new(), 0, 0);
        while i < text.len() {
            let hit = self
                .added
                .iter()
                .find(|(s, _)| text.as_bytes()[i..].starts_with(s.as_bytes()));
            if let Some((s, id)) = hit {
                self.segment(&text[from..i], from == 0, &mut out);
                out.push(*id);
                i += s.len();
                from = i;
            } else {
                i += text[i..].chars().next().map_or(1, char::len_utf8);
            }
        }
        self.segment(&text[from..], from == 0, &mut out);
        out
    }

    fn segment(&self, s: &str, at_start: bool, out: &mut Vec<u32>) {
        if s.is_empty() {
            return;
        }
        let s = self.norms.iter().fold(s.to_string(), |s, n| n.apply(s));
        let words = self.pres.iter().fold(vec![s], |w, p| p.apply(w, at_start));
        for w in &words {
            self.word(w, out);
        }
    }

    fn word(&self, w: &str, out: &mut Vec<u32>) {
        match &self.model {
            Model::Bpe(_) => unreachable!("handled by `encode_plain`"),
            Model::WordPiece {
                vocab,
                unk,
                prefix,
                longest_word,
            } => {
                let ends: Vec<usize> = w.char_indices().map(|(i, _)| i).chain([w.len()]).collect();
                if ends.len() - 1 > *longest_word {
                    return out.push(*unk);
                }
                let (mut a, start) = (0, out.len());
                let mut piece = String::new();
                while a + 1 < ends.len() {
                    let found = (a + 1..ends.len()).rev().find_map(|b| {
                        piece.clear();
                        if a > 0 {
                            piece.push_str(prefix);
                        }
                        piece.push_str(&w[ends[a]..ends[b]]);
                        vocab.get(&piece).map(|id| (*id, b))
                    });
                    let Some((id, b)) = found else {
                        out.truncate(start);
                        return out.push(*unk);
                    };
                    out.push(id);
                    a = b;
                }
            }
            Model::Unigram {
                vocab,
                unk,
                unk_score,
                longest_piece,
            } => {
                // the most probable way to cut the word into pieces
                let ends: Vec<usize> = w.char_indices().map(|(i, _)| i).chain([w.len()]).collect();
                let n = ends.len() - 1;
                let mut best: Vec<(f64, usize, Option<u32>)> =
                    vec![(f64::NEG_INFINITY, 0, None); n + 1];
                best[0].0 = 0.0;
                for a in 0..n {
                    let here = best[a].0;
                    let mut single = false;
                    for b in a + 1..=n.min(a + longest_piece) {
                        if let Some((id, s)) = vocab.get(&w[ends[a]..ends[b]]) {
                            single |= b == a + 1;
                            if here + s > best[b].0 {
                                best[b] = (here + s, a, Some(*id));
                            }
                        }
                    }
                    if !single && here + unk_score > best[a + 1].0 {
                        best[a + 1] = (here + unk_score, a, None);
                    }
                }
                let mut cut = Vec::new();
                let mut b = n;
                while b > 0 {
                    cut.push(best[b].2);
                    b = best[b].1;
                }
                // neighbouring unknown characters are one unknown token
                let mut last_unknown = false;
                for p in cut.into_iter().rev() {
                    match (p, unk) {
                        (Some(id), _) => out.push(id),
                        (None, Some(u)) if !last_unknown => out.push(*u),
                        _ => {}
                    }
                    last_unknown = p.is_none();
                }
            }
        }
    }
}

/// The special tokens a post-processor puts before and after a single text.
fn surround(v: &Value) -> Result<(Vec<u32>, Vec<u32>)> {
    let id = |x: &Value| x.as_u64().and_then(|n| u32::try_from(n).ok());
    match v.get("type").and_then(Value::as_str) {
        None | Some("ByteLevel") => Ok((Vec::new(), Vec::new())),
        Some("BertProcessing" | "RobertaProcessing") => {
            let of = |k: &str| {
                v.get(k)
                    .and_then(|p| id(p.get(1)?))
                    .ok_or_else(|| bad(format!("the post-processor has no '{k}' token")))
            };
            Ok((vec![of("cls")?], vec![of("sep")?]))
        }
        Some("TemplateProcessing") => {
            let (mut before, mut after, mut seen) = (Vec::new(), Vec::new(), false);
            for p in v
                .get("single")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if p.get("Sequence").is_some() {
                    seen = true;
                } else if let Some(n) = p.pointer("/SpecialToken/id").and_then(Value::as_str) {
                    let ids = v
                        .get("special_tokens")
                        .and_then(|s| s.get(n)?.get("ids")?.as_array())
                        .ok_or_else(|| bad(format!("the template's token '{n}' has no ids")))?;
                    let to = if seen { &mut after } else { &mut before };
                    to.extend(ids.iter().filter_map(id));
                }
            }
            Ok((before, after))
        }
        Some("Sequence") => {
            let (mut before, mut after) = (Vec::new(), Vec::new());
            for p in v
                .get("processors")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let (b, a) = surround(p)?;
                before.splice(0..0, b);
                after.extend(a);
            }
            Ok((before, after))
        }
        Some(t) => Err(bad(format!("unsupported post-processor {t}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn wordpiece() -> TextTokenizer {
        let words = [
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "un", "##aff", "##able", "hello", ",", "cafe",
            "世", "[MASK]", "!",
        ];
        let vocab: serde_json::Map<String, Value> = words
            .iter()
            .enumerate()
            .map(|(i, w)| (w.to_string(), json!(i)))
            .collect();
        let j = json!({
            "normalizer": {"type": "BertNormalizer"}, "pre_tokenizer": {"type": "BertPreTokenizer"},
            "added_tokens": [{"id": 11, "content": "[MASK]"}],
            "post_processor": {"type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "[CLS]"}}, {"Sequence": {"id": "A"}}, {"SpecialToken": {"id": "[SEP]"}}],
                "special_tokens": {"[CLS]": {"ids": [2]}, "[SEP]": {"ids": [3]}}},
            "model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": vocab}
        });
        TextTokenizer::from_hf_json(&j.to_string()).unwrap()
    }

    #[test]
    fn wordpiece_normalises_splits_and_takes_the_longest_pieces() {
        let t = wordpiece();
        assert_eq!(
            t.encode("Hello, unaffable CAFÉ世!", 512),
            [2, 7, 8, 4, 5, 6, 9, 10, 12, 3]
        );
        assert_eq!(t.encode("hello [MASK] unknowable", 512), [2, 7, 11, 1, 3]);
        assert_eq!(
            t.encode("hello hello hello", 4),
            [2, 7, 7, 3],
            "cut, but closed"
        );
        assert_eq!(t.encode("", 9), [2, 3]);
    }

    #[test]
    fn unigram_takes_the_most_probable_cut_and_merges_unknowns() {
        let j = json!({
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "WhitespaceSplit"},
                {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"}]},
            "post_processor": {"type": "RobertaProcessing", "sep": ["</s>", 2], "cls": ["<s>", 0]},
            "model": {"type": "Unigram", "unk_id": 3, "vocab": [["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0],
                ["▁", -4.0], ["▁ab", -2.0], ["c", -3.0], ["▁a", -1.0], ["bc", -1.5], ["b", -5.0]]}
        });
        let t = TextTokenizer::from_hf_json(&j.to_string()).unwrap();
        assert_eq!(t.encode("abc  ab xyz", 99), [0, 7, 8, 5, 4, 3, 2]);
    }

    #[test]
    fn unknown_rules_and_damaged_files_are_errors() {
        for j in [
            json!({"model": {"type": "WordPiece", "vocab": {"a": 0}}}),
            json!({"model": {"type": "Unigram", "vocab": [["a"]]}}),
            json!({"normalizer": {"type": "Weird"}, "model": {"type": "Unigram", "vocab": []}}),
            json!({"normalizer": {"type": "Precompiled", "precompiled_charsmap": "AAAA"}, "model": {"type": "Unigram", "vocab": []}}),
            json!({"normalizer": {"type": "Precompiled", "precompiled_charsmap": "/////w=="}, "model": {"type": "Unigram", "vocab": []}}),
        ] {
            assert!(TextTokenizer::from_hf_json(&j.to_string()).is_err(), "{j}");
        }
        // a map whose trie points outside itself is ignored, not followed
        let mut b = 4u32.to_le_bytes().to_vec();
        b.extend(u32::MAX.to_le_bytes());
        let m = Charsmap::parse(&base64::engine::general_purpose::STANDARD.encode(b)).unwrap();
        assert_eq!(m.apply("héllo"), "héllo");
    }
}
