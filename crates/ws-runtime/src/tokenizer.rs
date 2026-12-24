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
    let mut printable: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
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
    let back = table
        .iter()
        .enumerate()
        .map(|(b, c)| (*c, b as u8))
        .collect();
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
    /// Present for SentencePiece-style (Llama/Gemma) vocabularies.
    spm: Option<Spm>,
    /// Beginning-of-sequence token and whether encoders should prepend it.
    pub bos: Option<u32>,
    pub add_bos: bool,
    /// Tokens that end a generation.
    pub eos: Vec<u32>,
    /// The model's own text-splitting rules (Llama 3, Qwen, GPT-2), when its tokenizer.json has them.
    pretok: Option<PreTok>,
    /// A piece that is a token as a whole is not taken apart, even where the merges do not lead to it.
    whole_words: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Behavior {
    Isolated,
    Removed,
    MergedWithPrevious,
    MergedWithNext,
}

#[derive(Clone)]
struct Step {
    re: std::sync::Arc<fancy_regex::Regex>,
    behavior: Behavior,
    invert: bool,
}

#[derive(Clone)]
struct PreTok {
    steps: Vec<Step>,
    add_prefix_space: bool,
}

const GPT2_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

fn compile(p: &str) -> Result<std::sync::Arc<fancy_regex::Regex>> {
    fancy_regex::Regex::new(p)
        .map(std::sync::Arc::new)
        .map_err(|e| Error::Tokenizer(format!("pre-tokenizer pattern: {e}")))
}

/// Reads a Hugging Face `pre_tokenizer` description. `None` when it uses a stage this reader does not know.
fn parse_pretok(v: &serde_json::Value) -> Result<Option<PreTok>> {
    let mut steps = Vec::new();
    let mut add_prefix_space = false;
    fn walk(v: &serde_json::Value, steps: &mut Vec<Step>, aps: &mut bool) -> Result<bool> {
        match v.get("type").and_then(|t| t.as_str()) {
            Some("Sequence") => {
                for p in v
                    .get("pretokenizers")
                    .and_then(|p| p.as_array())
                    .into_iter()
                    .flatten()
                {
                    if !walk(p, steps, aps)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Some("Split") => {
                let pat = v
                    .get("pattern")
                    .ok_or_else(|| Error::Tokenizer("Split without a pattern".into()))?;
                let src = match (
                    pat.get("Regex").and_then(|r| r.as_str()),
                    pat.get("String").and_then(|r| r.as_str()),
                ) {
                    (Some(r), _) => r.to_string(),
                    (None, Some(lit)) => fancy_regex::escape(lit).into_owned(),
                    _ => return Ok(false),
                };
                let behavior = match v.get("behavior").and_then(|b| b.as_str()) {
                    Some("Isolated") | Some("Contiguous") => Behavior::Isolated,
                    Some("Removed") => Behavior::Removed,
                    Some("MergedWithPrevious") => Behavior::MergedWithPrevious,
                    Some("MergedWithNext") => Behavior::MergedWithNext,
                    _ => return Ok(false),
                };
                steps.push(Step {
                    re: compile(&src)?,
                    behavior,
                    invert: v.get("invert").and_then(|i| i.as_bool()).unwrap_or(false),
                });
                Ok(true)
            }
            Some("ByteLevel") => {
                *aps |= v
                    .get("add_prefix_space")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false);
                if v.get("use_regex").and_then(|b| b.as_bool()).unwrap_or(true) {
                    steps.push(Step {
                        re: compile(GPT2_PATTERN)?,
                        behavior: Behavior::Isolated,
                        invert: false,
                    });
                }
                Ok(true)
            }
            Some("Digits") => {
                let individual = v
                    .get("individual_digits")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false);
                steps.push(Step {
                    re: compile(if individual { r"\p{N}" } else { r"\p{N}+" })?,
                    behavior: Behavior::Isolated,
                    invert: false,
                });
                Ok(true)
            }
            _ => Ok(false),
        }
    }
    if v.is_null() || !walk(v, &mut steps, &mut add_prefix_space)? {
        return Ok(None);
    }
    Ok(Some(PreTok {
        steps,
        add_prefix_space,
    }))
}

impl PreTok {
    fn split(&self, text: &str) -> Vec<String> {
        let owned;
        let text = if self.add_prefix_space && !text.starts_with(' ') {
            owned = format!(" {text}");
            &owned
        } else {
            text
        };
        let mut pieces: Vec<String> = vec![text.to_string()];
        for step in &self.steps {
            let mut next = Vec::new();
            for piece in &pieces {
                step.apply(piece, &mut next);
            }
            pieces = next;
        }
        pieces.retain(|p| !p.is_empty());
        pieces
    }
}

impl Step {
    fn apply(&self, text: &str, out: &mut Vec<String>) {
        // segments alternate between matches and the gaps around them
        let mut segs: Vec<(usize, usize, bool)> = Vec::new();
        let mut at = 0;
        for m in self.re.find_iter(text).flatten() {
            if m.start() == m.end() {
                continue;
            }
            if m.start() > at {
                segs.push((at, m.start(), false));
            }
            segs.push((m.start(), m.end(), true));
            at = m.end();
        }
        if at < text.len() {
            segs.push((at, text.len(), false));
        }
        for seg in segs.iter_mut() {
            seg.2 ^= self.invert;
        }
        match self.behavior {
            Behavior::Isolated => out.extend(segs.iter().map(|(a, b, _)| text[*a..*b].to_string())),
            Behavior::Removed => out.extend(
                segs.iter()
                    .filter(|s| !s.2)
                    .map(|(a, b, _)| text[*a..*b].to_string()),
            ),
            Behavior::MergedWithPrevious => {
                let mut cur: Option<String> = None;
                for (a, b, is_match) in segs {
                    match (&mut cur, is_match) {
                        (Some(c), true) => c.push_str(&text[a..b]),
                        _ => {
                            out.extend(cur.take());
                            cur = Some(text[a..b].to_string());
                        }
                    }
                }
                out.extend(cur);
            }
            Behavior::MergedWithNext => {
                let mut pending = String::new();
                for (a, b, is_match) in segs {
                    if is_match {
                        pending.push_str(&text[a..b]);
                    } else {
                        out.push(format!("{pending}{}", &text[a..b]));
                        pending.clear();
                    }
                }
                if !pending.is_empty() {
                    out.push(pending);
                }
            }
        }
    }
}

#[derive(Clone)]
struct Spm {
    scores: Vec<f32>,
    /// Token id for each raw byte (`<0xNN>`), when the vocabulary has them.
    byte_ids: Vec<Option<u32>>,
    /// Token id -> byte, for decoding.
    id_byte: HashMap<u32, u8>,
    add_space_prefix: bool,
    unk: Option<u32>,
}

impl Tokenizer {
    pub fn new(
        tokens: Vec<String>,
        merges: Vec<(String, String)>,
        specials: Vec<(String, u32)>,
    ) -> Result<Tokenizer> {
        let (to_char, to_byte) = byte_chars();
        let vocab: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        // Small vocabularies (SmolLM's) leave out bytes that their training text did not have, and such bytes are then
        // dropped, as other engines do. One without the letters is not a byte-level vocabulary at all.
        if let Some(b) =
            (b'a'..=b'z').find(|b| !vocab.contains_key(&to_char[*b as usize].to_string()))
        {
            return Err(Error::Tokenizer(format!(
                "vocabulary lacks the single-byte token for byte {b}"
            )));
        }
        let ranks = merges
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, m)| (m, i))
            .collect();
        let mut specials = specials;
        specials.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        Ok(Tokenizer {
            vocab,
            tokens,
            ranks,
            merge_list: merges,
            specials,
            to_char,
            to_byte,
            spm: None,
            bos: None,
            add_bos: false,
            eos: Vec::new(),
            pretok: None,
            whole_words: false,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Whether every token number means the same in both.
    pub fn same_tokens(&self, other: &Tokenizer) -> bool {
        self.tokens == other.tokens
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.vocab.get(s).copied().or_else(|| {
            self.specials
                .iter()
                .find(|(k, _)| k == s)
                .map(|(_, id)| *id)
        })
    }

    /// Reads a Hugging Face `tokenizer.json`: byte-level BPE (GPT-2, Llama 3, Qwen)
    /// or SentencePiece-style BPE with `▁` spaces and byte fallback (Llama 2, Gemma, Mistral).
    pub fn from_hf_json(text: &str) -> Result<Tokenizer> {
        let v: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| Error::Tokenizer(format!("tokenizer.json: {e}")))?;
        let model = v
            .get("model")
            .ok_or_else(|| Error::Tokenizer("no 'model' section".into()))?;
        let vocab_obj = model.get("vocab").and_then(|x| x.as_object());
        let (to_char, _) = byte_chars();
        let byte_level = vocab_obj.is_some_and(|m| {
            (b'!'..=b'~')
                .chain(*b" ")
                .all(|b| m.contains_key(&to_char[b as usize].to_string()))
        });
        let sentencepiece = model
            .get("byte_fallback")
            .and_then(|b| b.as_bool())
            .unwrap_or(false)
            || (!byte_level && vocab_obj.is_some_and(|m| m.keys().any(|k| k.starts_with('▁'))));
        if sentencepiece && !byte_level {
            return Tokenizer::from_hf_spm_json(&v);
        }
        let vocab = model
            .get("vocab")
            .and_then(|x| x.as_object())
            .ok_or_else(|| Error::Tokenizer("no vocabulary".into()))?;
        let mut tokens = vec![String::new(); vocab.len()];
        for (t, id) in vocab {
            let id = id
                .as_u64()
                .ok_or_else(|| Error::Tokenizer("non-numeric token id".into()))?
                as usize;
            *tokens
                .get_mut(id)
                .ok_or_else(|| Error::Tokenizer("token ids are not contiguous".into()))? =
                t.clone();
        }
        let merges = model
            .get("merges")
            .and_then(|m| m.as_array())
            .ok_or_else(|| Error::Tokenizer("no merges".into()))?
            .iter()
            .map(|m| match m {
                serde_json::Value::String(s) => s
                    .split_once(' ')
                    .map(|(a, b)| (a.to_string(), b.to_string())),
                serde_json::Value::Array(a) if a.len() == 2 => {
                    Some((a[0].as_str()?.to_string(), a[1].as_str()?.to_string()))
                }
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::Tokenizer("malformed merge entry".into()))?;
        let mut specials = Vec::new();
        for a in v
            .get("added_tokens")
            .and_then(|a| a.as_array())
            .into_iter()
            .flatten()
        {
            if let (Some(c), Some(id)) = (
                a.get("content").and_then(|c| c.as_str()),
                a.get("id").and_then(|i| i.as_u64()),
            ) {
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
        let mut t = Tokenizer::new(tokens, merges, specials)?;
        t.pretok = parse_pretok(v.get("pre_tokenizer").unwrap_or(&serde_json::Value::Null))?;
        t.whole_words = model.get("ignore_merges").and_then(|b| b.as_bool()) == Some(true);
        // a TemplateProcessing post-processor that starts with a special token means "prepend BOS"
        fn first_special(v: &serde_json::Value) -> Option<String> {
            if let Some(single) = v.get("single").and_then(|s| s.as_array()) {
                return single
                    .first()?
                    .get("SpecialToken")?
                    .get("id")?
                    .as_str()
                    .map(String::from);
            }
            v.get("processors")?
                .as_array()?
                .iter()
                .find_map(first_special)
        }
        if let Some(id) = v.get("post_processor").and_then(first_special) {
            t.bos = t
                .vocab
                .get(&id)
                .copied()
                .or_else(|| t.specials.iter().find(|(s, _)| *s == id).map(|(_, i)| *i));
            t.add_bos = t.bos.is_some();
        }
        t.eos = [
            "<|end_of_text|>",
            "<|eot_id|>",
            "<|im_end|>",
            "<|endoftext|>",
        ]
        .iter()
        .filter_map(|n| t.token_id(n))
        .collect();
        Ok(t)
    }

    /// The text each token stands for, for constrained decoding: `None` for special
    /// tokens and for byte pieces that are not valid standalone text.
    pub fn token_texts(&self) -> Vec<Option<String>> {
        let special = |id: usize| self.specials.iter().any(|(_, s)| *s as usize == id);
        (0..self.tokens.len())
            .map(|id| {
                if special(id) || self.tokens[id].is_empty() {
                    return None;
                }
                match &self.spm {
                    Some(spm) => match spm.id_byte.get(&(id as u32)) {
                        Some(b) => (*b < 0x80).then(|| (*b as char).to_string()),
                        None => Some(self.tokens[id].replace('▁', " ")),
                    },
                    None => {
                        let bytes: Vec<u8> = self.tokens[id]
                            .chars()
                            .filter_map(|c| self.to_byte.get(&c).copied())
                            .collect();
                        String::from_utf8(bytes).ok()
                    }
                }
            })
            .collect()
    }

    /// `encode`, preceded by the BOS token when the model expects one.
    pub fn encode_prompt(&self, text: &str) -> Vec<u32> {
        let mut v = Vec::new();
        if self.add_bos
            && let Some(b) = self.bos
        {
            v.push(b);
        }
        v.extend(self.encode(text));
        v
    }

    /// Builds a SentencePiece-style tokenizer (Llama, Gemma): pieces use `▁`
    /// for spaces, merges are driven by piece scores, and bytes without a
    /// piece fall back to `<0xNN>` tokens.
    pub fn new_spm(
        tokens: Vec<String>,
        scores: Vec<f32>,
        types: Vec<i64>,
        add_space_prefix: bool,
    ) -> Result<Tokenizer> {
        if tokens.len() != scores.len() || (!types.is_empty() && types.len() != tokens.len()) {
            return Err(Error::Tokenizer(
                "tokens, scores and token types disagree in length".into(),
            ));
        }
        let vocab: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let mut byte_ids = vec![None; 256];
        let mut id_byte = HashMap::new();
        let mut specials = Vec::new();
        let mut unk = None;
        for (i, t) in tokens.iter().enumerate() {
            let ty = types.get(i).copied().unwrap_or(1);
            if ty == 6 || (t.len() == 6 && t.starts_with("<0x") && t.ends_with('>')) {
                if let Ok(b) = u8::from_str_radix(&t[3..t.len() - 1], 16) {
                    byte_ids[b as usize] = Some(i as u32);
                    id_byte.insert(i as u32, b);
                }
            } else if ty == 2 {
                unk = Some(i as u32);
            } else if (ty == 3 || ty == 4) && !t.is_empty() {
                specials.push((t.clone(), i as u32));
            }
        }
        specials.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let (to_char, to_byte) = byte_chars();
        Ok(Tokenizer {
            vocab,
            tokens,
            ranks: HashMap::new(),
            merge_list: Vec::new(),
            specials,
            to_char,
            to_byte,
            spm: Some(Spm {
                scores,
                byte_ids,
                id_byte,
                add_space_prefix,
                unk,
            }),
            bos: None,
            add_bos: false,
            eos: Vec::new(),
            pretok: None,
            whole_words: false,
        })
    }

    /// Reads the tokenizer tables of a GGUF header (`gpt2` byte-level BPE or `llama` SentencePiece).
    pub fn from_gguf(h: &crate::gguf::Header) -> Result<Tokenizer> {
        let tokens = h
            .strings("tokenizer.ggml.tokens")
            .ok_or_else(|| Error::Tokenizer("GGUF has no tokenizer.ggml.tokens".into()))?;
        let kind = h.str("tokenizer.ggml.model").unwrap_or("llama");
        let mut add_bos = kind != "gpt2";
        let mut t = match kind {
            "gpt2" => {
                let merges = h
                    .strings("tokenizer.ggml.merges")
                    .ok_or_else(|| Error::Tokenizer("GGUF has no tokenizer.ggml.merges".into()))?
                    .iter()
                    .map(|m| {
                        m.split_once(' ')
                            .map(|(a, b)| (a.to_string(), b.to_string()))
                    })
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| Error::Tokenizer("malformed merge entry".into()))?;
                let types = h.ints("tokenizer.ggml.token_type").unwrap_or_default();
                let specials = tokens
                    .iter()
                    .enumerate()
                    .filter(|(i, t)| matches!(types.get(*i), Some(3 | 4)) && !t.is_empty())
                    .map(|(i, t)| (t.clone(), i as u32))
                    .collect();
                let mut t = Tokenizer::new(tokens, merges, specials)?;
                let pre = h.str("tokenizer.ggml.pre").unwrap_or("default");
                let rules = crate::presplit::rules(pre).ok_or_else(|| {
                    Error::Tokenizer(format!(
                        "the way this file splits text ('{pre}') is not known here; pass the model's tokenizer.json"
                    ))
                })?;
                add_bos = rules.add_bos;
                t.whole_words = rules.whole_words;
                t.pretok = Some(PreTok {
                    steps: rules
                        .steps
                        .iter()
                        .map(|p| {
                            Ok(Step {
                                re: compile(p)?,
                                behavior: Behavior::Isolated,
                                invert: false,
                            })
                        })
                        .collect::<Result<_>>()?,
                    add_prefix_space: false,
                });
                t
            }
            "llama" | "gemma" => {
                let scores = h
                    .floats("tokenizer.ggml.scores")
                    .unwrap_or_else(|| vec![0.0; tokens.len()]);
                let types = h.ints("tokenizer.ggml.token_type").unwrap_or_default();
                Tokenizer::new_spm(
                    tokens,
                    scores,
                    types,
                    h.bool("tokenizer.ggml.add_space_prefix").unwrap_or(true),
                )?
            }
            other => {
                return Err(Error::Tokenizer(format!(
                    "unsupported tokenizer model '{other}'"
                )));
            }
        };
        t.bos = h
            .u64("tokenizer.ggml.bos_token_id")
            .map(|v| v as u32)
            .or_else(|| t.vocab.get("<s>").copied().filter(|_| t.spm.is_some()));
        t.add_bos = h
            .bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(add_bos && t.bos.is_some());
        t.eos = [
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.eot_token_id",
            "tokenizer.ggml.eom_token_id",
        ]
        .iter()
        .filter_map(|k| h.u64(k))
        .map(|v| v as u32)
        .collect();
        Ok(t)
    }

    fn spm_encode(&self, text: &str, first_segment: bool) -> Vec<u32> {
        let spm = self.spm.as_ref().expect("spm tokenizer");
        if text.is_empty() {
            return Vec::new();
        }
        let mut s = String::with_capacity(text.len() + 3);
        if spm.add_space_prefix && first_segment {
            s.push('▁');
        }
        s.extend(text.chars().map(|c| if c == ' ' { '▁' } else { c }));
        // initial symbols: single characters
        struct Sym {
            text: String,
            prev: isize,
            next: isize,
            alive: bool,
        }
        let mut syms: Vec<Sym> = s
            .chars()
            .enumerate()
            .map(|(i, c)| Sym {
                text: c.to_string(),
                prev: i as isize - 1,
                next: i as isize + 1,
                alive: true,
            })
            .collect();
        if let Some(last) = syms.last_mut() {
            last.next = -1;
        }
        #[derive(PartialEq)]
        struct Bigram {
            score: f32,
            left: usize,
            right: usize,
            size: usize,
        }
        impl Eq for Bigram {}
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Bigram {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering {
                self.score.total_cmp(&o.score).then(o.left.cmp(&self.left))
            }
        }
        let mut heap = std::collections::BinaryHeap::new();
        let try_push =
            |heap: &mut std::collections::BinaryHeap<Bigram>, syms: &[Sym], l: isize, r: isize| {
                if l < 0 || r < 0 {
                    return;
                }
                let (l, r) = (l as usize, r as usize);
                let merged = format!("{}{}", syms[l].text, syms[r].text);
                if let Some(id) = self.vocab.get(&merged) {
                    heap.push(Bigram {
                        score: spm.scores[*id as usize],
                        left: l,
                        right: r,
                        size: merged.len(),
                    });
                }
            };
        for i in 0..syms.len().saturating_sub(1) {
            try_push(&mut heap, &syms, i as isize, i as isize + 1);
        }
        while let Some(b) = heap.pop() {
            if !syms[b.left].alive
                || !syms[b.right].alive
                || syms[b.left].text.len() + syms[b.right].text.len() != b.size
            {
                continue;
            }
            let right_text = std::mem::take(&mut syms[b.right].text);
            syms[b.left].text.push_str(&right_text);
            syms[b.right].alive = false;
            let next = syms[b.right].next;
            syms[b.left].next = next;
            if next >= 0 {
                syms[next as usize].prev = b.left as isize;
            }
            let prev = syms[b.left].prev;
            try_push(&mut heap, &syms, prev, b.left as isize);
            try_push(&mut heap, &syms, b.left as isize, next);
        }
        // symbol 0 is never absorbed (merges fold the right symbol into the left), and live
        // symbols link only to live symbols, so following `next` from 0 visits exactly the survivors
        let mut out = Vec::new();
        let mut i = 0isize;
        while i >= 0 {
            let sym = &syms[i as usize];
            match self.vocab.get(&sym.text) {
                Some(id) => out.push(*id),
                None => out.extend(
                    sym.text
                        .bytes()
                        .filter_map(|b| spm.byte_ids[b as usize].or(spm.unk)),
                ),
            }
            i = sym.next;
        }
        out
    }

    fn spm_decode(&self, spm: &Spm, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            let Some(t) = self.tokens.get(*id as usize) else {
                continue;
            };
            if let Some(b) = spm.id_byte.get(id) {
                bytes.push(*b);
            } else if self.specials.iter().any(|(_, s)| s == id) {
                bytes.extend_from_slice(t.as_bytes());
            } else {
                bytes.extend_from_slice(t.replace('▁', " ").as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn from_hf_spm_json(v: &serde_json::Value) -> Result<Tokenizer> {
        let model = &v["model"];
        let vocab = model
            .get("vocab")
            .and_then(|x| x.as_object())
            .ok_or_else(|| Error::Tokenizer("no vocabulary".into()))?;
        let mut tokens = vec![String::new(); vocab.len()];
        for (t, id) in vocab {
            let id = id
                .as_u64()
                .ok_or_else(|| Error::Tokenizer("non-numeric token id".into()))?
                as usize;
            *tokens
                .get_mut(id)
                .ok_or_else(|| Error::Tokenizer("token ids are not contiguous".into()))? =
                t.clone();
        }
        let mut types = vec![1i64; tokens.len()];
        let mut scores = vec![0f32; tokens.len()];
        let index: HashMap<&str, usize> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.as_str(), i))
            .collect();
        // a merge's rank becomes the score of the piece it creates: earlier merges win
        for (rank, m) in model
            .get("merges")
            .and_then(|m| m.as_array())
            .into_iter()
            .flatten()
            .enumerate()
        {
            let pair = match m {
                serde_json::Value::String(s) => s
                    .split_once(' ')
                    .map(|(a, b)| (a.to_string(), b.to_string())),
                serde_json::Value::Array(a) if a.len() == 2 => Some((
                    a[0].as_str().unwrap_or("").to_string(),
                    a[1].as_str().unwrap_or("").to_string(),
                )),
                _ => None,
            }
            .ok_or_else(|| Error::Tokenizer("malformed merge entry".into()))?;
            if let Some(&id) = index.get(format!("{}{}", pair.0, pair.1).as_str())
                && scores[id] == 0.0
            {
                scores[id] = -(rank as f32) - 1.0;
            }
        }
        for (i, t) in tokens.iter().enumerate() {
            if t.len() == 6
                && t.starts_with("<0x")
                && t.ends_with('>')
                && u8::from_str_radix(&t[3..5], 16).is_ok()
            {
                types[i] = 6;
            }
        }
        if let Some(unk) = model
            .get("unk_token")
            .and_then(|u| u.as_str())
            .and_then(|u| index.get(u))
        {
            types[*unk] = 2;
        }
        for a in v
            .get("added_tokens")
            .and_then(|a| a.as_array())
            .into_iter()
            .flatten()
        {
            if let (Some(c), Some(id)) = (
                a.get("content").and_then(|c| c.as_str()),
                a.get("id").and_then(|i| i.as_u64()),
            ) {
                let id = id as usize;
                if id >= tokens.len() {
                    tokens.resize(id + 1, String::new());
                    types.resize(id + 1, 1);
                    scores.resize(id + 1, 0.0);
                }
                tokens[id] = c.to_string();
                if a.get("special").and_then(|s| s.as_bool()).unwrap_or(false) && types[id] != 2 {
                    types[id] = 3;
                }
            }
        }
        // the normalizer decides whether a dummy "▁" is prepended to the text
        let norm = v
            .get("normalizer")
            .map(|n| n.to_string())
            .unwrap_or_default();
        let add_prefix = norm.contains("\"Prepend\"");
        let mut t = Tokenizer::new_spm(tokens, scores, types, add_prefix)?;
        t.bos = ["<bos>", "<s>"]
            .iter()
            .find_map(|n| t.vocab.get(*n).copied());
        t.add_bos = t.bos.is_some();
        t.eos = ["<eos>", "</s>"]
            .iter()
            .filter_map(|n| t.vocab.get(*n).copied())
            .collect();
        Ok(t)
    }

    /// Serialises as a Hugging Face `tokenizer.json` that [`from_hf_json`](Self::from_hf_json) reads back.
    pub fn to_hf_json(&self) -> String {
        let vocab: serde_json::Map<String, serde_json::Value> = self
            .tokens
            .iter()
            .enumerate()
            .filter(|(i, _)| !self.specials.iter().any(|(_, s)| *s as usize == *i))
            .map(|(i, t)| (t.clone(), serde_json::json!(i)))
            .collect();
        let merges: Vec<String> = self
            .merge_list
            .iter()
            .map(|(a, b)| format!("{a} {b}"))
            .collect();
        let added: Vec<serde_json::Value> = self
            .specials
            .iter()
            .map(|(c, id)| serde_json::json!({"id": id, "content": c, "special": true}))
            .collect();
        serde_json::json!({"model": {"type": "BPE", "vocab": vocab, "merges": merges}, "added_tokens": added}).to_string()
    }

    /// Learns merges from `corpus` until the vocabulary reaches `vocab_size`
    /// (at least 256 byte tokens plus specials). Deterministic.
    pub fn train(corpus: &str, vocab_size: usize, specials: &[&str]) -> Result<Tokenizer> {
        let (to_char, _) = byte_chars();
        let mut tokens: Vec<String> = (0..256).map(|b| to_char[b].to_string()).collect();
        let mut words: HashMap<Vec<String>, usize> = HashMap::new();
        for piece in pre_split(corpus) {
            let w: Vec<String> = piece
                .bytes()
                .map(|b| to_char[b as usize].to_string())
                .collect();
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
            let Some((best, count)) = pairs
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))
            else {
                break;
            };
            if count < 2 {
                break;
            }
            let merged = format!("{}{}", best.0, best.1);
            words = words.into_iter().fold(HashMap::new(), |mut acc, (w, n)| {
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
        let mut parts: Vec<String> = piece
            .bytes()
            .map(|b| self.to_char[b as usize].to_string())
            .collect();
        if self.whole_words
            && let Some(id) = self.vocab.get(&parts.concat())
        {
            return vec![*id];
        }
        loop {
            let best = parts
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| {
                    self.ranks
                        .get(&(w[0].clone(), w[1].clone()))
                        .map(|r| (*r, i))
                })
                .min();
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts.splice(i..i + 2, [merged]);
        }
        parts
            .iter()
            .flat_map(|p| match self.vocab.get(p) {
                Some(id) => vec![*id],
                // merged to something that is no token: its bytes, without those that have none
                None => p
                    .chars()
                    .filter_map(|c| self.vocab.get(c.encode_utf8(&mut [0; 4]) as &str).copied())
                    .collect(),
            })
            .collect()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // the earliest special token in what remains, longest first on ties
            let found = self
                .specials
                .iter()
                .filter_map(|(s, id)| rest.find(s.as_str()).map(|p| (p, s.len(), *id)))
                .min_by_key(|(p, len, _)| (*p, std::cmp::Reverse(*len)));
            let (plain, special, tail) = match found {
                Some((p, len, id)) => (&rest[..p], Some(id), &rest[p + len..]),
                None => (rest, None, ""),
            };
            if self.spm.is_some() {
                // a special token splits the text, so only the first segment gets the dummy prefix
                out.extend(self.spm_encode(plain, out.is_empty()));
            } else {
                let pieces = match &self.pretok {
                    Some(p) => p.split(plain),
                    None => pre_split(plain),
                };
                for piece in pieces {
                    out.extend(self.bpe(&piece));
                }
            }
            if let Some(id) = special {
                out.push(id);
            }
            rest = tail;
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        if let Some(spm) = &self.spm {
            return self.spm_decode(spm, ids);
        }
        let mut bytes = Vec::new();
        for id in ids {
            let Some(t) = self.tokens.get(*id as usize) else {
                continue;
            };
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
    fn a_vocabulary_without_the_bytes_utf8_never_uses_still_loads() {
        let full = tok();
        let (to_char, _) = byte_chars();
        let absent: Vec<String> = [0xC0usize, 0xC1, 0xF5, 0xFF]
            .iter()
            .map(|b| to_char[*b].to_string())
            .collect();
        // keep ids stable by blanking the absent single-byte tokens rather than removing them
        let tokens: Vec<String> = full
            .tokens
            .iter()
            .map(|t| {
                if absent.contains(t) {
                    format!("<unused:{t}>")
                } else {
                    t.clone()
                }
            })
            .collect();
        let t = Tokenizer::new(tokens, full.merge_list.clone(), Vec::new())
            .expect("missing never-occurring bytes are fine");
        let s = "ünïcödé — 日本語 🙂 the quick brown fox";
        assert_eq!(t.decode(&t.encode(s)), s);
        // a byte that valid text does use is still required
        let mut tokens: Vec<String> = full.tokens.clone();
        let ch = to_char[b'a' as usize].to_string();
        let at = tokens.iter().position(|t| *t == ch).unwrap();
        tokens[at] = "<gone>".into();
        assert!(Tokenizer::new(tokens, Vec::new(), Vec::new()).is_err());
    }

    #[test]
    fn any_text_round_trips_exactly() {
        let t = tok();
        for s in [
            "the quick brown fox",
            "  leading and trailing  ",
            "tabs\tand\nnewlines\r\n",
            "ünïcödé — 日本語 🙂",
            "12345 6789",
            "",
            "a",
            "!!??..",
            "x  y   z",
        ] {
            assert_eq!(t.decode(&t.encode(s)), s, "round trip of {s:?}");
        }
        let all_bytes: String = (0u8..128).map(|b| b as char).collect();
        assert_eq!(t.decode(&t.encode(&all_bytes)), all_bytes);
    }

    #[test]
    fn training_learns_common_words_as_single_tokens() {
        let t = tok();
        assert_eq!(
            t.encode(" the").len(),
            1,
            "a frequent word becomes one token"
        );
        assert!(
            t.encode("the quick brown fox jumps").len() < "the quick brown fox jumps".len() / 2
        );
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
        assert!(
            Tokenizer::from_hf_json(r#"{"model":{"vocab":{"a":0},"merges":[]}}"#).is_err(),
            "no byte tokens"
        );
    }

    #[test]
    fn pre_split_keeps_leading_spaces_with_words() {
        assert_eq!(pre_split("hello world"), vec!["hello", " world"]);
        assert_eq!(pre_split("a  b"), vec!["a", " ", " b"]);
        assert_eq!(pre_split("x=12"), vec!["x", "=", "12"]);
        assert_eq!(pre_split("end. "), vec!["end", ".", " "]);
    }
}

#[cfg(test)]
mod spm_tests {
    use super::*;

    /// A toy SentencePiece vocabulary: specials, byte fallbacks, characters, and merged pieces with scores.
    fn spm(add_prefix: bool) -> Tokenizer {
        let mut tokens = vec!["<unk>".to_string(), "<s>".into(), "</s>".into()];
        let mut types = vec![2i64, 3, 3];
        let mut scores = vec![0.0f32; 3];
        for b in 0..=255u32 {
            tokens.push(format!("<0x{b:02X}>"));
            types.push(6);
            scores.push(0.0);
        }
        for c in ["▁", "t", "h", "e", "a", "n", "d", "o", "g", "c", "▁t"] {
            tokens.push(c.to_string());
            types.push(1);
            scores.push(-10.0);
        }
        // merged pieces: higher (less negative) score merges first
        for (p, s) in [
            ("th", -3.0f32),
            ("he", -4.0),
            ("▁the", -1.0),
            ("▁and", -1.5),
            ("an", -5.0),
            ("nd", -5.5),
            ("▁dog", -2.0),
            ("do", -6.0),
            ("og", -6.5),
            ("▁th", -2.5),
            ("▁do", -3.0),
            ("▁an", -3.5),
        ] {
            tokens.push(p.to_string());
            types.push(1);
            scores.push(s);
        }
        let mut t = Tokenizer::new_spm(tokens, scores, types, add_prefix).unwrap();
        t.bos = Some(1);
        t.add_bos = true;
        t
    }

    fn hf_spm_json(prepend: bool) -> String {
        let mut vocab = serde_json::Map::new();
        let mut toks: Vec<String> = vec!["<unk>".into(), "<bos>".into(), "<eos>".into()];
        toks.extend((0..=255u32).map(|b| format!("<0x{b:02X}>")));
        toks.extend(
            [
                "▁", "t", "h", "e", "th", "▁th", "▁the", "d", "o", "g", "do", "▁do", "▁dog",
            ]
            .map(String::from),
        );
        for (i, t) in toks.iter().enumerate() {
            vocab.insert(t.clone(), serde_json::json!(i));
        }
        let normalizer = if prepend {
            serde_json::json!({"type": "Sequence", "normalizers": [{"type": "Prepend", "prepend": "▁"}, {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]})
        } else {
            serde_json::json!({"type": "Replace", "pattern": {"String": " "}, "content": "▁"})
        };
        serde_json::json!({
            "normalizer": normalizer,
            "model": {"type": "BPE", "unk_token": "<unk>", "byte_fallback": true, "vocab": vocab, "merges": ["t h", "▁ th", "▁th e", "d o", "▁ do", "▁do g"]},
            "added_tokens": [{"id": 0, "content": "<unk>", "special": true}, {"id": 1, "content": "<bos>", "special": true}, {"id": 2, "content": "<eos>", "special": true}]
        })
        .to_string()
    }

    #[test]
    fn hugging_face_sentencepiece_style_tokenizers_load_and_merge_by_rank() {
        let t = Tokenizer::from_hf_json(&hf_spm_json(false)).unwrap();
        let pieces = |s: &str| {
            t.encode(s)
                .iter()
                .map(|i| t.tokens[*i as usize].clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            pieces("the dog"),
            vec!["th", "e", "▁dog"],
            "no dummy prefix: the first word has no leading ▁"
        );
        assert_eq!(pieces(" the dog"), vec!["▁the", "▁dog"]);
        assert_eq!(t.decode(&t.encode("the dog")), "the dog");
        assert_eq!((t.bos, t.add_bos, t.eos.clone()), (Some(1), true, vec![2]));
        assert_eq!(t.encode_prompt("the")[0], 1);
        // bytes with no piece fall back to <0xNN>; everything round-trips
        for s in ["日本語 the", "ünï", "x\ty\n"] {
            assert_eq!(t.decode(&t.encode(s)), s);
        }
        let p = Tokenizer::from_hf_json(&hf_spm_json(true)).unwrap();
        let pp: Vec<String> = p
            .encode("the dog")
            .iter()
            .map(|i| p.tokens[*i as usize].clone())
            .collect();
        assert_eq!(
            pp,
            vec!["▁the", "▁dog"],
            "a Prepend normalizer adds the dummy prefix"
        );
        assert_eq!(
            p.encode("<eos>"),
            vec![2],
            "special tokens in the text are recognised"
        );
    }

    #[test]
    fn highest_scoring_merges_win_and_text_round_trips() {
        let t = spm(true);
        let ids = t.encode("the dog and the");
        let pieces: Vec<&str> = ids.iter().map(|i| t.tokens[*i as usize].as_str()).collect();
        assert_eq!(pieces, vec!["▁the", "▁dog", "▁and", "▁the"], "{pieces:?}");
        assert_eq!(
            t.decode(&ids),
            " the dog and the",
            "the dummy prefix shows up as a leading space"
        );
        assert_eq!(t.decode(&ids).strip_prefix(' ').unwrap(), "the dog and the");
    }

    #[test]
    fn the_prefix_is_optional_and_bos_is_added_on_request() {
        let t = spm(false);
        assert_eq!(t.decode(&t.encode("the")), "the");
        assert_eq!(t.encode_prompt("the")[0], 1);
        assert_eq!(t.encode_prompt("the").len(), t.encode("the").len() + 1);
        let mut no_bos = spm(false);
        no_bos.add_bos = false;
        assert_eq!(no_bos.encode_prompt("the"), no_bos.encode("the"));
    }

    #[test]
    fn characters_outside_the_vocabulary_fall_back_to_bytes_and_round_trip() {
        let t = spm(false);
        for s in ["日本語", "ünï", "🙂 the", "x\ty", "the\n"] {
            assert_eq!(t.decode(&t.encode(s)), s, "{s:?}");
        }
        // 日 is 3 bytes -> 3 byte tokens
        assert_eq!(t.encode("日").len(), 3);
    }

    #[test]
    fn control_tokens_in_the_text_are_recognised() {
        let t = spm(false);
        let ids = t.encode("the</s>the");
        assert_eq!(ids.iter().filter(|i| **i == 2).count(), 1);
        assert_eq!(t.decode(&ids), "the</s>the");
    }

    #[test]
    fn long_input_is_handled_efficiently() {
        let t = spm(true);
        let text = "the dog and the dog ".repeat(2000);
        let started = std::time::Instant::now();
        let ids = t.encode(&text);
        assert!(started.elapsed().as_secs() < 5, "{:?}", started.elapsed());
        assert_eq!(
            t.decode(&ids).trim_start(),
            text.trim_start().trim_end().to_string() + " "
        );
    }

    #[test]
    fn gguf_tokenizer_tables_load_for_both_kinds() {
        use crate::gguf::{Value, parse_header, writer::write};
        let s = |x: &str| Value::Str(x.into());
        // gpt2-style: byte tokens + one merge
        let (to_char, _) = byte_chars();
        let mut toks: Vec<Value> = to_char.iter().map(|c| s(&c.to_string())).collect();
        toks.push(s("th"));
        toks.push(s("<|eot|>"));
        let mut types = vec![Value::I64(1); 257];
        types.push(Value::I64(3));
        let bytes = write(
            &[
                ("general.architecture", s("llama")),
                ("tokenizer.ggml.model", s("gpt2")),
                ("tokenizer.ggml.tokens", Value::Array(toks)),
                ("tokenizer.ggml.merges", Value::Array(vec![s("t h")])),
                ("tokenizer.ggml.token_type", Value::Array(types)),
                ("tokenizer.ggml.eos_token_id", Value::U64(257)),
                ("tokenizer.ggml.bos_token_id", Value::U64(256)),
                ("tokenizer.ggml.add_bos_token", Value::Bool(false)),
            ],
            &[],
        );
        let t = Tokenizer::from_gguf(&parse_header(&bytes).unwrap()).unwrap();
        assert_eq!(t.encode("th"), vec![256]);
        assert_eq!(t.encode("th<|eot|>"), vec![256, 257]);
        assert_eq!(t.eos, vec![257]);
        assert!(!t.add_bos);
        // llama-style
        let bytes = write(
            &[
                ("tokenizer.ggml.model", s("llama")),
                (
                    "tokenizer.ggml.tokens",
                    Value::Array(vec![s("<unk>"), s("▁"), s("a"), s("▁a")]),
                ),
                (
                    "tokenizer.ggml.scores",
                    Value::Array(vec![
                        Value::F64(0.0),
                        Value::F64(-2.0),
                        Value::F64(-2.0),
                        Value::F64(-1.0),
                    ]),
                ),
                (
                    "tokenizer.ggml.token_type",
                    Value::Array(vec![
                        Value::I64(2),
                        Value::I64(1),
                        Value::I64(1),
                        Value::I64(1),
                    ]),
                ),
            ],
            &[],
        );
        let t = Tokenizer::from_gguf(&parse_header(&bytes).unwrap()).unwrap();
        assert_eq!(t.encode("a"), vec![3], "▁ + a merge into ▁a");
        let bad = write(
            &[
                ("tokenizer.ggml.model", s("unigram")),
                ("tokenizer.ggml.tokens", Value::Array(vec![s("a")])),
            ],
            &[],
        );
        assert!(Tokenizer::from_gguf(&parse_header(&bad).unwrap()).is_err());
        assert!(Tokenizer::from_gguf(&parse_header(&write(&[], &[])).unwrap()).is_err());
    }
}
