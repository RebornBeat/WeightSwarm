//! Chat prompt formats. Instruction-tuned models expect their own markup
//! around each turn; the format is recognised from the special tokens the
//! tokenizer defines.

use crate::tokenizer::Tokenizer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatTemplate {
    /// `<|im_start|>role\n…<|im_end|>` (Qwen, many fine-tunes).
    ChatMl,
    /// `<start_of_turn>user\n…<end_of_turn>` (Gemma).
    Gemma,
    /// `<|start_header_id|>role<|end_header_id|>\n\n…<|eot_id|>` (Llama 3).
    Llama3,
    /// `User: … / Assistant:` for models without a chat format.
    Plain,
}

pub struct Message<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

impl ChatTemplate {
    pub fn detect(t: &Tokenizer) -> ChatTemplate {
        if t.token_id("<|im_start|>").is_some() {
            ChatTemplate::ChatMl
        } else if t.token_id("<start_of_turn>").is_some() {
            ChatTemplate::Gemma
        } else if t.token_id("<|start_header_id|>").is_some() {
            ChatTemplate::Llama3
        } else {
            ChatTemplate::Plain
        }
    }

    /// The text that makes the model answer as the assistant. A leading BOS
    /// token is *not* included: the tokenizer adds it.
    pub fn render(self, messages: &[Message<'_>]) -> String {
        let mut out = String::new();
        match self {
            ChatTemplate::ChatMl => {
                for m in messages {
                    out.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
                }
                out.push_str("<|im_start|>assistant\n");
            }
            ChatTemplate::Gemma => {
                // Gemma has no system role: a system message leads the first user turn
                let mut system = String::new();
                for m in messages {
                    match m.role {
                        "system" => {
                            system.push_str(m.content);
                            system.push_str("\n\n");
                        }
                        role => {
                            let role = if role == "assistant" { "model" } else { "user" };
                            out.push_str(&format!("<start_of_turn>{role}\n{}{}<end_of_turn>\n", if role == "user" { std::mem::take(&mut system) } else { String::new() }, m.content));
                        }
                    }
                }
                out.push_str("<start_of_turn>model\n");
            }
            ChatTemplate::Llama3 => {
                for m in messages {
                    out.push_str(&format!("<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>", m.role, m.content));
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            ChatTemplate::Plain => {
                for m in messages {
                    let name = match m.role {
                        "system" => "System",
                        "assistant" => "Assistant",
                        _ => "User",
                    };
                    out.push_str(&format!("{name}: {}\n", m.content));
                }
                out.push_str("Assistant:");
            }
        }
        out
    }

    /// Special tokens that end the assistant's turn.
    pub fn end_tokens(self, t: &Tokenizer) -> Vec<u32> {
        let names: &[&str] = match self {
            ChatTemplate::ChatMl => &["<|im_end|>", "<|endoftext|>"],
            ChatTemplate::Gemma => &["<end_of_turn>"],
            ChatTemplate::Llama3 => &["<|eot_id|>", "<|end_of_text|>"],
            ChatTemplate::Plain => &["</s>", "<|endoftext|>"],
        };
        let mut v: Vec<u32> = names.iter().filter_map(|n| t.token_id(n)).chain(t.eos.iter().copied()).collect();
        v.sort_unstable();
        v.dedup();
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok_with(specials: &[&str]) -> Tokenizer {
        Tokenizer::train(&"the quick brown fox ".repeat(30), 300, specials).unwrap()
    }

    fn msgs() -> Vec<Message<'static>> {
        vec![Message { role: "system", content: "be brief" }, Message { role: "user", content: "hi" }, Message { role: "assistant", content: "hello" }, Message { role: "user", content: "bye" }]
    }

    #[test]
    fn the_format_is_recognised_from_the_vocabulary() {
        assert_eq!(ChatTemplate::detect(&tok_with(&["<|im_start|>", "<|im_end|>"])), ChatTemplate::ChatMl);
        assert_eq!(ChatTemplate::detect(&tok_with(&["<start_of_turn>", "<end_of_turn>"])), ChatTemplate::Gemma);
        assert_eq!(ChatTemplate::detect(&tok_with(&["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"])), ChatTemplate::Llama3);
        assert_eq!(ChatTemplate::detect(&tok_with(&[])), ChatTemplate::Plain);
    }

    #[test]
    fn each_format_renders_every_turn_and_ends_with_the_assistant_prompt() {
        assert_eq!(
            ChatTemplate::ChatMl.render(&msgs()),
            "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nhello<|im_end|>\n<|im_start|>user\nbye<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            ChatTemplate::Gemma.render(&msgs()),
            "<start_of_turn>user\nbe brief\n\nhi<end_of_turn>\n<start_of_turn>model\nhello<end_of_turn>\n<start_of_turn>user\nbye<end_of_turn>\n<start_of_turn>model\n",
            "the system message joins the first user turn; 'assistant' becomes 'model'"
        );
        assert_eq!(
            ChatTemplate::Llama3.render(&msgs()[1..2]),
            "<|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        assert_eq!(ChatTemplate::Plain.render(&msgs()), "System: be brief\nUser: hi\nAssistant: hello\nUser: bye\nAssistant:");
    }

    #[test]
    fn a_conversation_that_grows_keeps_its_earlier_text_as_a_prefix() {
        // this is what makes prefix-cache reuse work across turns
        for t in [ChatTemplate::ChatMl, ChatTemplate::Gemma, ChatTemplate::Llama3, ChatTemplate::Plain] {
            let short = t.render(&msgs()[1..2]);
            let long = t.render(&msgs()[1..4]);
            let stem = short.trim_end_matches("Assistant:").trim_end_matches("<|im_start|>assistant\n").trim_end_matches("<start_of_turn>model\n").trim_end_matches("<|start_header_id|>assistant<|end_header_id|>\n\n");
            assert!(long.starts_with(stem), "{t:?}");
        }
    }

    #[test]
    fn end_tokens_come_from_the_vocabulary() {
        let t = tok_with(&["<start_of_turn>", "<end_of_turn>"]);
        let end = ChatTemplate::Gemma.end_tokens(&t);
        assert_eq!(end, vec![t.token_id("<end_of_turn>").unwrap()]);
        assert!(ChatTemplate::ChatMl.end_tokens(&t).is_empty(), "absent tokens are not invented");
    }
}
