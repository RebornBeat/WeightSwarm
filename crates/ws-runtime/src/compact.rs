//! Makes long conversations fit (lever 108): when a chat no longer leaves room for an answer, its oldest messages are replaced
//! by notes: what the user said, word for word as far as it is short, and a summary of the rest that the model itself writes
//! part by part. The system message and the latest messages stay as they are.
//!
//! What a model leaves out of its summary is gone from its view, so this happens only when asked for
//! (`serve --compact-context`) and answers say that it did.

use std::collections::VecDeque;

use serde_json::{Value, json};

/// Summaries remembered, so that a conversation that goes on pays for each part once.
const KEPT: usize = 256;

pub(crate) const INSTRUCTION: &str = "Write down in a few short sentences what the following part of a conversation settles: names, numbers, dates, decisions, file names, results and open questions. Leave out greetings, small talk and repetition.";

/// A conversation split for compaction, as positions in its messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cut {
    /// Leading system messages.
    pub system: usize,
    /// First message that stays; those between are summarised.
    pub keep: usize,
}

fn role(m: &Value) -> &str {
    m.get("role").and_then(|r| r.as_str()).unwrap_or("")
}

pub(crate) fn text(m: &Value) -> Option<&str> {
    m.get("content").and_then(|c| c.as_str())
}

/// Keeps as many of the latest messages as fit into `room` tokens (always the last one), beginning with one of the user's.
/// `None` when there is nothing to summarise or a message is more than text.
pub(crate) fn cut(messages: &[Value], room: usize, tokens: impl Fn(&str) -> usize) -> Option<Cut> {
    if messages.iter().any(|m| text(m).is_none()) {
        return None;
    }
    let system = messages.iter().take_while(|m| role(m) == "system").count();
    let mut keep = messages.len().checked_sub(1).filter(|k| *k > system)?;
    let mut used = tokens(text(&messages[keep])?);
    while keep > system + 1 {
        used += tokens(text(&messages[keep - 1])?) + 8;
        if used > room {
            break;
        }
        keep -= 1;
    }
    // an answer without its question would read as if the model had begun
    while keep + 1 < messages.len() && role(&messages[keep]) != "user" {
        keep += 1;
    }
    Some(Cut { system, keep })
}

/// What the user said in `messages`, one line each: the shortest of them that fit into `room` tokens together, in order.
pub(crate) fn said(messages: &[Value], room: usize, tokens: impl Fn(&str) -> usize) -> String {
    let mut lines: Vec<(usize, usize, String)> = messages
        .iter()
        .enumerate()
        .filter(|(_, m)| role(m) == "user")
        .filter_map(|(i, m)| {
            let line = format!("- {}\n", text(m)?.trim().replace('\n', " "));
            Some((tokens(&line), i, line))
        })
        .collect();
    lines.sort();
    let mut left = room;
    lines.retain(|(n, ..)| {
        let fits = *n <= left;
        left -= if fits { *n } else { 0 };
        fits
    });
    lines.sort_by_key(|(_, i, _)| *i);
    lines.into_iter().map(|(.., l)| l).collect()
}

/// The conversation with the notes in the place of what they cover.
pub(crate) fn rebuilt(messages: &[Value], c: Cut, notes: &str) -> Vec<Value> {
    let mut system: String = messages[..c.system]
        .iter()
        .filter_map(text)
        .collect::<Vec<_>>()
        .join("\n\n");
    if !system.is_empty() {
        system.push_str("\n\n");
    }
    system.push_str("Notes of the conversation so far:\n");
    system.push_str(notes);
    let mut out = vec![json!({"role": "system", "content": system})];
    out.extend_from_slice(&messages[c.keep..]);
    out
}

/// Cuts the messages into passages of at most `most` tokens for one summarising request each. A message that is longer alone
/// is split.
pub(crate) fn passages(
    messages: &[Value],
    most: usize,
    tokens: impl Fn(&str) -> usize,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut size = usize::MAX;
    let mut put = |piece: &str| {
        let n = tokens(piece);
        if size.saturating_add(n) > most {
            out.push(String::new());
            size = 0;
        }
        out.last_mut().expect("pushed above").push_str(piece);
        size += n;
    };
    for m in messages {
        let line = format!("{}: {}\n", role(m), text(m).unwrap_or("").trim());
        let mut rest = line.as_str();
        while tokens(rest) > most {
            // halve until it fits; every round leaves something out of `rest`
            let mut at = rest.len();
            while tokens(&rest[..at]) > most && at > 1 {
                at = rest.floor_char_boundary(at / 2).max(1);
                while !rest.is_char_boundary(at) {
                    at += 1;
                }
                if at <= 4 {
                    break;
                }
            }
            put(&rest[..at]);
            rest = &rest[at..];
        }
        put(rest);
    }
    out
}

/// Notes by what they cover.
#[derive(Default)]
pub(crate) struct Notes(VecDeque<([u8; 32], String)>);

impl Notes {
    pub fn key(messages: &[Value]) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        for m in messages {
            for part in [role(m), text(m).unwrap_or("")] {
                h.update(&(part.len() as u64).to_le_bytes());
                h.update(part.as_bytes());
            }
        }
        *h.finalize().as_bytes()
    }

    /// The notes of the longest beginning of `messages` that has some, and how many messages that is.
    pub fn longest(&self, messages: &[Value]) -> (usize, String) {
        for n in (1..=messages.len()).rev() {
            let k = Self::key(&messages[..n]);
            if let Some((_, s)) = self.0.iter().find(|(x, _)| *x == k) {
                return (n, s.clone());
            }
        }
        (0, String::new())
    }

    pub fn put(&mut self, messages: &[Value], notes: String) {
        self.0.push_back((Self::key(messages), notes));
        if self.0.len() > KEPT {
            self.0.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat(n: usize) -> Vec<Value> {
        let mut v = vec![json!({"role": "system", "content": "be brief"})];
        for i in 0..n {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            v.push(json!({"role": role, "content": format!("message {i} has five words")}));
        }
        v
    }

    fn words(s: &str) -> usize {
        s.split_whitespace().count()
    }

    #[test]
    fn the_latest_messages_stay_and_begin_with_the_user() {
        let m = chat(9);
        // three messages of 5 + 8 fit into 35, but the third from the end is the assistant's... of the last nine, 8, 7, 6
        let c = cut(&m, 35, words).unwrap();
        assert_eq!(c.system, 1);
        assert_eq!(role(&m[c.keep]), "user");
        assert!(c.keep >= 7 && c.keep < m.len());
        let r = rebuilt(&m, c, "the notes");
        assert_eq!(r.len(), 1 + m.len() - c.keep);
        assert!(
            text(&r[0]).unwrap().starts_with("be brief")
                && text(&r[0]).unwrap().ends_with("the notes")
        );
        assert_eq!(r.last(), m.last());
        // nothing between the system message and the last one
        assert_eq!(cut(&chat(1), 0, words), None);
        let mut picture = chat(5);
        picture[1]["content"] = json!([{"type": "image_url"}]);
        assert_eq!(cut(&picture, 10, words), None);
    }

    #[test]
    fn what_the_user_said_is_kept_word_for_word_while_it_fits() {
        let mut m = chat(6);
        assert_eq!(said(&m, 100, words).lines().count(), 3);
        assert!(said(&m, 100, words).starts_with("- message 0 has five words\n- message 2"));
        m[1]["content"] = json!("a very long story ".repeat(30));
        let s = said(&m, 20, words);
        assert!(!s.contains("story") && s.contains("message 2") && s.contains("message 4"));
        assert_eq!(said(&m, 0, words), "");
    }

    #[test]
    fn passages_hold_everything_in_order_and_long_messages_are_split() {
        let m = chat(9);
        let p = passages(&m, 13, words);
        assert!(p.iter().all(|p| words(p) <= 13));
        let all = p.concat();
        for i in 0..9 {
            assert!(all.contains(&format!("message {i} has")));
        }
        let long = vec![json!({"role": "user", "content": "ein größeres wort ".repeat(50)})];
        let p = passages(&long, 20, words);
        assert!(p.len() >= 8 && p.concat().contains("größeres"));
        let bytes = passages(&long, 1, str::len);
        assert_eq!(
            bytes.concat().trim(),
            format!("user: {}", "ein größeres wort ".repeat(50)).trim()
        );
    }

    #[test]
    fn notes_are_found_for_the_longest_beginning() {
        let m = chat(8);
        let mut n = Notes::default();
        assert_eq!(n.longest(&m).0, 0);
        n.put(&m[..3], "three".into());
        n.put(&m[..5], "five".into());
        assert_eq!(n.longest(&m), (5, "five".into()));
        let mut other = m.clone();
        other[4]["content"] = json!("changed");
        assert_eq!(n.longest(&other), (3, "three".into()));
    }
}
