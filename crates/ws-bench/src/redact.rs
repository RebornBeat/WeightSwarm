//! Removing what must not leave a user's machine from the files of a report bundle: access tokens, the
//! user's name and home path, and addresses. A bundle is something people post or mail, so the rule is
//! conservative: if it looks like a secret, it goes.

/// Prefixes of well-known secret formats; the run of token characters after the prefix is replaced.
const TOKEN_PREFIXES: &[&str] = &[
    "hf_",
    "sk-",
    "ghp_",
    "gho_",
    "github_pat_",
    "AKIA",
    "xoxb-",
    "xoxp-",
    "glpat-",
    "ASIA",
];

fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

pub fn redact(text: &str, home: Option<&str>, user: Option<&str>) -> String {
    let mut s = text.to_string();
    if let Some(h) = home.filter(|h| h.len() > 1) {
        s = s.replace(h, "~");
    }
    if let Some(u) =
        user.filter(|u| u.len() > 2 && !["root", "user", "ubuntu", "admin"].contains(u))
    {
        s = s.replace(u, "<user>");
    }
    s = scrub_tokens(&s);
    s = scrub_bearer(&s);
    scrub_ips(&s)
}

fn scrub_tokens(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let boundary = i == 0 || !is_token_char(chars[i - 1]);
        let mut hit = None;
        if boundary {
            for p in TOKEN_PREFIXES {
                let pc: Vec<char> = p.chars().collect();
                if chars[i..].starts_with(&pc) {
                    let mut j = i + pc.len();
                    while j < chars.len() && is_token_char(chars[j]) {
                        j += 1;
                    }
                    // a bare prefix like "sk-" in prose is not a token; require a body
                    if j - i - pc.len() >= 12 {
                        hit = Some(j);
                    }
                    break;
                }
            }
        }
        match hit {
            Some(j) => {
                out.push_str("<redacted-token>");
                i = j;
            }
            None => {
                out.push(chars[i]);
                i += 1;
            }
        }
    }
    out
}

fn scrub_bearer(s: &str) -> String {
    let mut out = Vec::new();
    for line in s.lines() {
        let lower = line.to_ascii_lowercase();
        match lower.find("bearer ") {
            Some(p) => out.push(format!("{}Bearer <redacted>", &line[..p])),
            None => out.push(line.to_string()),
        }
    }
    let mut r = out.join("\n");
    if s.ends_with('\n') {
        r.push('\n');
    }
    r
}

/// Replaces dotted-quad IPv4 addresses other than loopback and 0.0.0.0.
fn scrub_ips(s: &str) -> String {
    let b: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_digit()
            && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == '.'))
        {
            let mut j = i;
            while j < b.len() && (b[j].is_ascii_digit() || b[j] == '.') {
                j += 1;
            }
            let cand: String = b[i..j].iter().collect();
            let parts: Vec<&str> = cand.trim_end_matches('.').split('.').collect();
            let is_ip = parts.len() == 4
                && parts.iter().all(|p| {
                    !p.is_empty() && p.len() <= 3 && p.parse::<u16>().is_ok_and(|n| n <= 255)
                });
            if is_ip
                && !(cand.starts_with("127.") || cand.starts_with("0.0.0.0"))
                && (j >= b.len() || !b[j].is_ascii_alphanumeric())
            {
                out.push_str("<ip>");
                i = j;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_of_known_formats_are_removed_but_prose_is_not() {
        let t = "HF_TOKEN=hf_AbCdEfGhIjKlMnOpQrStUv and key sk-abcdefghijklmnopqrstu, also the word task-based and sk-x";
        let r = redact(t, None, None);
        assert!(!r.contains("AbCdEf") && !r.contains("abcdefghijkl"));
        assert_eq!(r.matches("<redacted-token>").count(), 2);
        assert!(r.contains("task-based") && r.contains("sk-x"));
    }

    #[test]
    fn bearer_lines_home_user_and_ips_are_scrubbed() {
        let t = "authorization: Bearer abc.def\nloading /home/jdoe/models/x.gguf for jdoe\nconnect 192.168.1.20:8080 and 127.0.0.1:8080 and 10.0.0.1\nversion 1.2.3.4.5";
        let r = redact(t, Some("/home/jdoe"), Some("jdoe"));
        assert!(!r.contains("abc.def") && !r.contains("jdoe") && !r.contains("192.168"));
        assert!(r.contains("~/models/x.gguf") && r.contains("127.0.0.1:8080"));
        assert!(r.contains("<ip>:8080") && r.contains("<ip>"));
        assert!(
            r.contains("version 1.2.3.4.5"),
            "five parts is not an address"
        );
    }

    #[test]
    fn short_or_generic_usernames_are_left_alone() {
        assert_eq!(redact("root ubuntu", None, Some("root")), "root ubuntu");
        assert_eq!(redact("hello", Some("/"), None), "hello");
    }
}
