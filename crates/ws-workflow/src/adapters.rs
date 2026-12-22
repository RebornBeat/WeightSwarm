//! Adapter (LoRA) management: compatibility with the resident base model
//! and a byte-budgeted LRU of loaded adapters. Switching adapters changes
//! the *task*, not the base weights' numerical identity, so it is the cheap
//! way to change behaviour mid-session.

use std::collections::{BTreeMap, BTreeSet};

use ws_core::ObjectId;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Adapter {
    pub id: String,
    /// The base model (manifest root) it was trained against.
    pub base: ObjectId,
    pub rank: u32,
    pub target_modules: BTreeSet<String>,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseInfo {
    pub root: ObjectId,
    pub modules: BTreeSet<String>,
    pub max_rank: u32,
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum Incompatible {
    #[error("adapter was trained for a different base model")]
    WrongBase,
    #[error("adapter targets modules the base does not have: {0:?}")]
    UnknownModules(Vec<String>),
    #[error("adapter rank {0} exceeds the runtime limit {1}")]
    RankTooHigh(u32, u32),
    #[error("adapter ({0} bytes) cannot fit the adapter budget ({1} bytes)")]
    TooLarge(u64, u64),
}

pub fn check(a: &Adapter, base: &BaseInfo) -> Result<(), Incompatible> {
    if a.base != base.root {
        return Err(Incompatible::WrongBase);
    }
    let unknown: Vec<String> = a
        .target_modules
        .difference(&base.modules)
        .cloned()
        .collect();
    if !unknown.is_empty() {
        return Err(Incompatible::UnknownModules(unknown));
    }
    if a.rank > base.max_rank {
        return Err(Incompatible::RankTooHigh(a.rank, base.max_rank));
    }
    Ok(())
}

pub struct AdapterCache {
    base: BaseInfo,
    budget: u64,
    used: u64,
    tick: u64,
    loaded: BTreeMap<String, (Adapter, u64)>,
    active: Option<String>,
}

impl AdapterCache {
    pub fn new(base: BaseInfo, budget: u64) -> Self {
        AdapterCache {
            base,
            budget,
            used: 0,
            tick: 0,
            loaded: BTreeMap::new(),
            active: None,
        }
    }

    pub fn active(&self) -> Option<&str> {
        self.active.as_deref()
    }
    pub fn loaded(&self) -> Vec<&str> {
        self.loaded.keys().map(String::as_str).collect()
    }
    pub fn used_bytes(&self) -> u64 {
        self.used
    }

    /// Makes `a` the active adapter, loading it (and evicting the least
    /// recently used inactive adapters) as needed. Returns the adapters
    /// evicted and whether a load was needed (`false` = already resident).
    pub fn activate(&mut self, a: &Adapter) -> Result<(Vec<String>, bool), Incompatible> {
        check(a, &self.base)?;
        if a.bytes > self.budget {
            return Err(Incompatible::TooLarge(a.bytes, self.budget));
        }
        self.tick += 1;
        if let Some(e) = self.loaded.get_mut(&a.id) {
            e.1 = self.tick;
            self.active = Some(a.id.clone());
            return Ok((vec![], false));
        }
        let mut evicted = Vec::new();
        while self.used + a.bytes > self.budget {
            let victim = self
                .loaded
                .iter()
                .filter(|(id, _)| self.active.as_deref() != Some(id.as_str()))
                .min_by_key(|(_, (_, t))| *t)
                .map(|(id, _)| id.clone());
            let Some(v) = victim else {
                return Err(Incompatible::TooLarge(a.bytes, self.budget - self.used));
            };
            let (ad, _) = self.loaded.remove(&v).expect("victim loaded");
            self.used -= ad.bytes;
            evicted.push(v);
        }
        self.used += a.bytes;
        self.loaded.insert(a.id.clone(), (a.clone(), self.tick));
        self.active = Some(a.id.clone());
        Ok((evicted, true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> BaseInfo {
        BaseInfo {
            root: ObjectId::of(b"base"),
            modules: ["q_proj", "k_proj", "v_proj", "o_proj"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            max_rank: 64,
        }
    }

    fn adapter(id: &str, mb: u64) -> Adapter {
        Adapter {
            id: id.into(),
            base: ObjectId::of(b"base"),
            rank: 16,
            target_modules: ["q_proj", "v_proj"].iter().map(|s| s.to_string()).collect(),
            bytes: mb << 20,
        }
    }

    #[test]
    fn compatibility_rules() {
        let b = base();
        assert!(check(&adapter("ok", 10), &b).is_ok());
        assert_eq!(
            check(
                &Adapter {
                    base: ObjectId::of(b"other"),
                    ..adapter("x", 1)
                },
                &b
            ),
            Err(Incompatible::WrongBase)
        );
        let bad_modules = Adapter {
            target_modules: ["q_proj", "gate_proj"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            ..adapter("x", 1)
        };
        assert_eq!(
            check(&bad_modules, &b),
            Err(Incompatible::UnknownModules(vec!["gate_proj".into()]))
        );
        assert_eq!(
            check(
                &Adapter {
                    rank: 128,
                    ..adapter("x", 1)
                },
                &b
            ),
            Err(Incompatible::RankTooHigh(128, 64))
        );
    }

    #[test]
    fn lru_loading_swapping_and_eviction() {
        let mut c = AdapterCache::new(base(), 100 << 20);
        let (a, b, d) = (adapter("sql", 40), adapter("code", 40), adapter("chat", 40));
        assert_eq!(c.activate(&a).unwrap(), (vec![], true));
        assert_eq!(c.activate(&b).unwrap(), (vec![], true));
        assert_eq!(
            c.activate(&a).unwrap(),
            (vec![], false),
            "already resident: a free switch"
        );
        assert_eq!(c.active(), Some("sql"));
        // the third does not fit: the least recently used *inactive* one goes
        let (ev, loaded) = c.activate(&d).unwrap();
        assert!(loaded);
        assert_eq!(ev, vec!["code".to_string()]);
        assert_eq!(c.loaded(), vec!["chat", "sql"]);
        assert!(c.used_bytes() <= 100 << 20);
        assert_eq!(
            c.activate(&adapter("huge", 500)),
            Err(Incompatible::TooLarge(500 << 20, 100 << 20))
        );
        assert!(
            c.activate(&Adapter {
                base: ObjectId::of(b"zzz"),
                ..adapter("alien", 1)
            })
            .is_err()
        );
    }
}
