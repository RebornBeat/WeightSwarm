//! Recognising expert tensors in the two layouts models ship in:
//! one tensor per expert (HF-style) and stacked expert tensors (GGUF-style).

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Role {
    Gate,
    Up,
    Down,
}

impl Role {
    pub const ALL: [Role; 3] = [Role::Gate, Role::Up, Role::Down];
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A tensor belonging to exactly one expert.
    PerExpert { expert: u32, role: Role },
    /// A tensor holding every expert, experts as the outermost axis.
    Stacked { role: Role },
    /// Always-active shared expert weights.
    Shared,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Classified {
    pub layer: u32,
    pub kind: Kind,
}

fn number_after(name: &str, key: &str) -> Option<u32> {
    let i = name.find(key)? + key.len();
    let digits: String = name[i..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

fn role_of(seg: &str) -> Option<Role> {
    Some(match seg {
        "gate_proj" | "w1" | "gate" => Role::Gate,
        "up_proj" | "w3" | "up" => Role::Up,
        "down_proj" | "w2" | "down" => Role::Down,
        _ => return None,
    })
}

/// Classifies a tensor name; `None` for tensors that are not expert weights.
pub fn classify(name: &str) -> Option<Classified> {
    // GGUF stacked experts: blk.{L}.ffn_{gate,up,down}_exps.weight
    if let Some(layer) = number_after(name, "blk.") {
        let role = if name.contains("ffn_gate_exps") {
            Some(Role::Gate)
        } else if name.contains("ffn_up_exps") {
            Some(Role::Up)
        } else if name.contains("ffn_down_exps") {
            Some(Role::Down)
        } else {
            None
        };
        if let Some(role) = role {
            return Some(Classified {
                layer,
                kind: Kind::Stacked { role },
            });
        }
        if name.contains("_shexp") {
            return Some(Classified {
                layer,
                kind: Kind::Shared,
            });
        }
    }
    let layer = number_after(name, "layers.")?;
    if name.contains("shared_expert") {
        return Some(Classified {
            layer,
            kind: Kind::Shared,
        });
    }
    let expert = number_after(name, "experts.")?;
    let after =
        &name[name.find(&format!("experts.{expert}."))? + format!("experts.{expert}.").len()..];
    let role = role_of(after.split('.').next()?)?;
    Some(Classified {
        layer,
        kind: Kind::PerExpert { expert, role },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognises_hf_per_expert_names() {
        for (name, layer, expert, role) in [
            (
                "model.layers.3.mlp.experts.17.gate_proj.weight",
                3,
                17,
                Role::Gate,
            ),
            (
                "model.layers.0.mlp.experts.0.down_proj.weight",
                0,
                0,
                Role::Down,
            ),
            (
                "model.layers.12.block_sparse_moe.experts.5.w1.weight",
                12,
                5,
                Role::Gate,
            ),
            (
                "model.layers.12.block_sparse_moe.experts.5.w2.weight",
                12,
                5,
                Role::Down,
            ),
            (
                "model.layers.12.block_sparse_moe.experts.5.w3.weight",
                12,
                5,
                Role::Up,
            ),
        ] {
            assert_eq!(
                classify(name),
                Some(Classified {
                    layer,
                    kind: Kind::PerExpert { expert, role }
                }),
                "{name}"
            );
        }
    }

    #[test]
    fn recognises_gguf_stacked_and_shared() {
        assert_eq!(
            classify("blk.7.ffn_up_exps.weight"),
            Some(Classified {
                layer: 7,
                kind: Kind::Stacked { role: Role::Up }
            })
        );
        assert_eq!(
            classify("blk.7.ffn_gate_shexp.weight"),
            Some(Classified {
                layer: 7,
                kind: Kind::Shared
            })
        );
        assert_eq!(
            classify("model.layers.2.mlp.shared_expert.up_proj.weight"),
            Some(Classified {
                layer: 2,
                kind: Kind::Shared
            })
        );
    }

    #[test]
    fn ignores_non_expert_tensors() {
        for n in [
            "model.embed_tokens.weight",
            "model.layers.3.self_attn.q_proj.weight",
            "model.layers.3.mlp.gate.weight",
            "blk.3.attn_q.weight",
            "model.layers.1.mlp.experts.4.bias",
        ] {
            assert_eq!(classify(n), None, "{n}");
        }
    }
}
