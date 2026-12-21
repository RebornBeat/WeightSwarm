//! Byte-level BPE tokenization (the GPT-2/Llama-3 family scheme).
//!
//! Text is split into pieces, each piece's UTF-8 bytes are mapped to
//! printable characters, and merges are applied lowest-rank-first. Because
//! the base alphabet is all 256 bytes, any text round-trips exactly.
//! Pre-splitting follows the usual shape (a word keeps its leading space,
//! digits and punctuation split apart) but is not a regex-for-regex copy of
//! any particular model's pattern, so token boundaries can differ slightly
//! from the reference tokenizer on unusual text; decoding is always exact.

use crate::{Error, Result};
use std::collections::HashMap;

fn byte_chars() -> ([char; 256], HashMap<char, u8>) {
    // GPT-2's mapping: printable bytes map to themselves, the rest to U+0100..
    let mut printable: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut table = ['\0'; 256];
    let mut extra = 0;
    for b in 0u32..256 {
        let c = if printable.contains(&b) {
            b
        } else {
            let c = 256 + extra;
            extra += 1;
            c
        };
        table[b as usize] = char::from_u32(c).expect("valid scalar");
    }
    printable.clear();
    let back = table.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
    (table, back)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Letter,
    Digit,
    Space,
    Other,
}

fn class(c: char) -> Class {
    if c.is_alphabetic() {
        Class::Letter
    } else if c.is_numeric() {
        Class::Digit
    } else if c.is_whitespace() {
        Class::Space
    } else {
        Class::Other
    }
}

/// Splits text into pieces such as `" world"`, `"123"`, `"!!"`.
fn pre_split(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let run_end = |from: usize, k: Class| {
        let mut j = from;
        while j < chars.len() && class(chars[j]) == k {
            j += 1;
        }
        j
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if class(chars[i]) == Class::Space {
            let j = run_end(i, Class::Space);
            if j < chars.len() && chars[j - 1] == ' ' {
                // the last space of the run leads the next word
                if j - 1 > i {
                    out.push(chars[i..j - 1].iter().collect());
                }
                let m = run_end(j, class(chars[j]));
                out.push(chars[j - 1..m].iter().collect());
                i = m;
            } else {
                out.push(chars[i..j].iter().collect());
                i = j;
            }
        } else {
            let j = run_end(i, class(chars[i]));
            out.push(chars[i..j].iter().collect());
            i = j;
        }
    }
    out
}

#[derive(Clone)]
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    tokens: Vec<String>,
    ranks: HashMap<(String, String), usize>,
    merge_list: Vec<(String, String)>,
    /// Literal strings recognised before BPE (e.g. `<|eot|>`).
    specials: Vec<(String, u32)>,
    to_char: [char; 256],
    to_byte: HashMap<char, u8>,
}

impl Tokenizer {
    pub fn new(tokens: Vec<String>, merges: Vec<(String, String)>, specials: Vec<(String, u32)>) -> Result<Tokenizer> {
        let (to_char, to_byte) = byte_chars();
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        if let Some(b) = to_char.iter().position(|c| !vocab.contains_key(&c.to_string())) {
            return Err(Error::Tokenizer(format!("vocabulary lacks the single-byte token for byte {b}")));
        }
        let ranks = merges.iter().cloned().enumerate().map(|(i, m)| (m, i)).collect();
        let mut specials = specials;
        specials.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        Ok(Tokenizer { vocab, tokens, ranks, merge_list: merges, specials, to_char, to_byte })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.vocab.get(s).copied().or_else(|| self.specials.iter().find(|(k, _)| k == s).map(|(_, id)| *id))
    }

    /// Reads a Hugging Face `tokenizer.json` with a byte-level BPE model.
    pub fn from_hf_json(text: &str) -> Result<Tokenizer> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| Error::Tokenizer(format!("tokenizer.json: {e}")))?;
        let model = v.get("model").ok_or_else(|| Error::Tokenizer("no 'model' section".into()))?;
        let vocab = model.get("vocab").and_then(|x| x.as_object()).ok_or_else(|| Error::Tokenizer("no vocabulary".into()))?;
        let mut tokens = vec![String::new(); vocab.len()];
        for (t, id) in vocab {
            let id = id.as_u64().ok_or_else(|| Error::Tokenizer("non-numeric token id".into()))? as usize;
            *tokens.get_mut(id).ok_or_else(|| Error::Tokenizer("token ids are not contiguous".into()))? = t.clone();
        }
        let merges = model
            .get("merges")
            .and_then(|m| m.as_array())
            .ok_or_else(|| Error::Tokenizer("no merges".into()))?
            .iter()
            .map(|m| match m {
                serde_json::Value::String(s) => s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())),
                serde_json::Value::Array(a) if a.len() == 2 => Some((a[0].as_str()?.to_string(), a[1].as_str()?.to_string())),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::Tokenizer("malformed merge entry".into()))?;
        let mut specials = Vec::new();
        for a in v.get("added_tokens").and_then(|a| a.as_array()).into_iter().flatten() {
            if let (Some(c), Some(id)) = (a.get("content").and_then(|c| c.as_str()), a.get("id").and_then(|i| i.as_u64())) {
                let id = id as usize;
                if id >= tokens.len() {
                    tokens.resize(id + 1, String::new());
                }
                if tokens[id].is_empty() {
                    tokens[id] = c.to_string();
                }
                specials.push((c.to_string(), id as u32));
            }
        }
        Tokenizer::new(tokens, merges, specials)
    }

    /// Serialises as a Hugging Face `tokenizer.json` that [`from_hf_json`](Self::from_hf_json) reads back.
    pub fn to_hf_json(&self) -> String {
        let vocab: serde_json::Map<String, serde_json::Value> = self.tokens.iter().enumerate().filter(|(i, _)| !self.specials.iter().any(|(_, s)| *s as usize == *i)).map(|(i, t)| (t.clone(), serde_json::json!(i))).collect();
        let merges: Vec<String> = self.merge_list.iter().map(|(a, b)| format!("{a} {b}")).collect();
        let added: Vec<serde_json::Value> = self.specials.iter().map(|(c, id)| serde_json::json!({"id": id, "content": c, "special": true})).collect();
        serde_json::json!({"model": {"type": "BPE", "vocab": vocab, "merges": merges}, "added_tokens": added}).to_string()
    }

    /// Learns merges from `corpus` until the vocabulary reaches `vocab_size`
    /// (at least 256 byte tokens plus specials). Deterministic.
    pub fn train(corpus: &str, vocab_size: usize, specials: &[&str]) -> Result<Tokenizer> {
        let (to_char, _) = byte_chars();
        let mut tokens: Vec<String> = (0..256).map(|b| to_char[b].to_string()).collect();
        let mut words: HashMap<Vec<String>, usize> = HashMap::new();
        for piece in pre_split(corpus) {
            let w: Vec<String> = piece.bytes().map(|b| to_char[b as usize].to_string()).collect();
            *words.entry(w).or_default() += 1;
        }
        let mut merges = Vec::new();
        while tokens.len() + specials.len() < vocab_size {
            let mut pairs: HashMap<(String, String), usize> = HashMap::new();
            for (w, n) in &words {
                for p in w.windows(2) {
                    *pairs.entry((p[0].clone(), p[1].clone())).or_default() += n;
                }
            }
            let Some((best, count)) = pairs.into_iter().max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0))) else { break };
            if count < 2 {
                break;
            }
            let merged = format!("{}{}", best.0, best.1);
            words = words
                .into_iter()
                .fold(HashMap::new(), |mut acc, (w, n)| {
                    let mut out = Vec::with_capacity(w.len());
                    let mut i = 0;
                    while i < w.len() {
                        if i + 1 < w.len() && w[i] == best.0 && w[i + 1] == best.1 {
                            out.push(merged.clone());
                            i += 2;
                        } else {
                            out.push(w[i].clone());
                            i += 1;
                        }
                    }
                    *acc.entry(out).or_default() += n;
                    acc
                });
            tokens.push(merged);
            merges.push(best);
        }
        let mut sp = Vec::new();
        for s in specials {
            sp.push((s.to_string(), tokens.len() as u32));
            tokens.push(s.to_string());
        }
        Tokenizer::new(tokens, merges, sp)
    }

    fn bpe(&self, piece: &str) -> Vec<u32> {
        let mut parts: Vec<String> = piece.bytes().map(|b| self.to_char[b as usize].to_string()).collect();
        loop {
            let best = parts.windows(2).enumerate().filter_map(|(i, w)| self.ranks.get(&(w[0].clone(), w[1].clone())).map(|r| (*r, i))).min();
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts.splice(i..i + 2, [merged]);
        }
        parts.iter().map(|p| self.vocab.get(p).copied().unwrap_or_else(|| self.vocab[&self.to_char[0].to_string()])).collect()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // the earliest special token in what remains, longest first on ties
            let found = self.specials.iter().filter_map(|(s, id)| rest.find(s.as_str()).map(|p| (p, s.len(), *id))).min_by_key(|(p, len, _)| (*p, std::cmp::Reverse(*len)));
            let (plain, special, tail) = match found {
                Some((p, len, id)) => (&rest[..p], Some(id), &rest[p + len..]),
                None => (rest, None, ""),
            };
            for piece in pre_split(plain) {
                out.extend(self.bpe(&piece));
            }
            if let Some(id) = special {
                out.push(id);
            }
            rest = tail;
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            let Some(t) = self.tokens.get(*id as usize) else { continue };
            if self.specials.iter().any(|(_, s)| s == id) {
                bytes.extend_from_slice(t.as_bytes());
            } else {
                bytes.extend(t.chars().filter_map(|c| self.to_byte.get(&c).copied()));
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CORPUS: &str = "the quick brown fox jumps over the lazy dog. the dog barks; the fox runs away. \
        numbers like 12345 and 2024 appear, as do symbols !? and tabs\tand\nnewlines.  Double  spaces too. \
        the quick brown fox again, the lazy dog again.";

    fn tok() -> Tokenizer {
        Tokenizer::train(&CORPUS.repeat(8), 400, &["<|end|>"]).unwrap()
    }

    #[test]
    fn any_text_round_trips_exactly() {
        let t = tok();
        for s in ["the quick brown fox", "  leading and trailing  ", "tabs\tand\nnewlines\r\n", "ünïcödé — 日本語 🙂", "12345 6789", "", "a", "!!??..", "x  y   z"] {
            assert_eq!(t.decode(&t.encode(s)), s, "round trip of {s:?}");
        }
        let all_bytes: String = (0u8..128).map(|b| b as char).collect();
        assert_eq!(t.decode(&t.encode(&all_bytes)), all_bytes);
    }

    #[test]
    fn training_learns_common_words_as_single_tokens() {
        let t = tok();
        assert_eq!(t.encode(" the").len(), 1, "a frequent word becomes one token");
        assert!(t.encode("the quick brown fox jumps").len() < "the quick brown fox jumps".len() / 2);
        assert!(t.vocab_size() > 256 && t.vocab_size() <= 400);
    }

    #[test]
    fn serialisation_round_trips() {
        let t = tok();
        let back = Tokenizer::from_hf_json(&t.to_hf_json()).unwrap();
        for s in ["the quick brown fox<|end|>", "numbers 12345", "ünï 🙂"] {
            assert_eq!(back.encode(s), t.encode(s));
        }
        assert_eq!(back.vocab_size(), t.vocab_size());
    }

    #[test]
    fn special_tokens_are_matched_literally_and_decode_back() {
        let t = tok();
        let ids = t.encode("the dog<|end|>the fox");
        let end = t.token_id("<|end|>").unwrap();
        assert_eq!(ids.iter().filter(|i| **i == end).count(), 1);
        assert_eq!(t.decode(&ids), "the dog<|end|>the fox");
        assert_eq!(t.encode("<|end|>"), vec![end]);
    }

    #[test]
    fn hf_tokenizer_json_loads() {
        let (to_char, _) = byte_chars();
        let mut vocab = serde_json::Map::new();
        for (b, c) in to_char.iter().enumerate() {
            vocab.insert(c.to_string(), serde_json::json!(b));
        }
        vocab.insert("th".into(), serde_json::json!(256));
        vocab.insert("the".into(), serde_json::json!(257));
        let j = serde_json::json!({"model": {"vocab": vocab, "merges": ["t h", "th e"]}, "added_tokens": [{"id": 258, "content": "<eos>", "special": true}]});
        let t = Tokenizer::from_hf_json(&j.to_string()).unwrap();
        assert_eq!(t.encode("the"), vec![257]);
        assert_eq!(t.encode("the<eos>"), vec![257, 258]);
        assert_eq!(t.decode(&[257, 258]), "the<eos>");
        assert!(Tokenizer::from_hf_json("{}").is_err());
        assert!(Tokenizer::from_hf_json(r#"{"model":{"vocab":{"a":0},"merges":[]}}"#).is_err(), "no byte tokens");
    }

    #[test]
    fn pre_split_keeps_leading_spaces_with_words() {
        assert_eq!(pre_split("hello world"), vec!["hello", " world"]);
        assert_eq!(pre_split("a  b"), vec!["a", " ", " b"]);
        assert_eq!(pre_split("x=12"), vec!["x", "=", "12"]);
        assert_eq!(pre_split("end. "), vec!["end", ".", " "]);
    }
}
