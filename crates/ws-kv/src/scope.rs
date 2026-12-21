use serde::{Deserialize, Serialize};
use ws_core::ObjectId;

/// Everything that must be identical for two token prefixes to share KV.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheScope {
    /// Exact weights (manifest root of the model actually loaded).
    pub model: ObjectId,
    pub tokenizer: ObjectId,
    /// Attached adapter, if any (a LoRA changes every layer's KV).
    pub adapter: Option<ObjectId>,
    /// Positional-encoding configuration (e.g. rope base/scaling).
    pub positional: String,
    /// Chat template identity, since it shapes the token stream.
    pub template: String,
    /// KV element format (a different cache dtype is a different cache).
    pub kv_format: String,
    /// Per-user/session secret. Distinct salts never share entries.
    pub security_salt: [u8; 16],
}

impl CacheScope {
    pub fn hash(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"weightswarm.kv.scope.v1\0");
        h.update(self.model.as_bytes());
        h.update(self.tokenizer.as_bytes());
        match &self.adapter {
            Some(a) => {
                h.update(&[1]);
                h.update(a.as_bytes());
            }
            None => {
                h.update(&[0]);
            }
        }
        for s in [&self.positional, &self.template, &self.kv_format] {
            h.update(&(s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
        h.update(&self.security_salt);
        *h.finalize().as_bytes()
    }
}
