//! Statements kept for the network: who has which package, under which name, made from what.
//!
//! Statements about a key live on the nodes whose ids are nearest to it, like provider records. A node keeps only so many keys,
//! gives up those farthest from its own id first, and forgets what is not renewed. So filling one node's shelf takes as many
//! keys near its id as it can hold, and what is lost there is still on the other nodes near the key.

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

use ws_core::origin::{Signed, Statements};
use ws_core::{Error, ObjectId, Result};
use ws_net::NodeId;

/// Largest answer: what fits a frame with room to spare.
pub const MAX_ANSWER: usize = 1 << 20;
/// Packages named in one answer.
pub const CATALOGUE: usize = 512;
/// Largest delivery of one peer.
pub const MAX_DELIVERY: usize = 512 << 10;
const KEEP_FOR: Duration = Duration::from_secs(14 * 86_400);

pub struct Shelf {
    dir: PathBuf,
    me: NodeId,
    max_keys: usize,
    keys: Mutex<std::collections::BTreeSet<ObjectId>>,
    /// Those of the keys that are packages.
    packages: Mutex<std::collections::BTreeSet<ObjectId>>,
}

impl Shelf {
    pub fn open(home: &std::path::Path, me: NodeId, max_keys: usize) -> Result<Shelf> {
        let dir = home.join("shelf");
        std::fs::create_dir_all(&dir)?;
        let shelf = Shelf {
            dir,
            me,
            max_keys,
            keys: Mutex::default(),
            packages: Mutex::default(),
        };
        shelf.expire()?;
        Ok(shelf)
    }

    /// Forgets what nobody renewed.
    pub fn expire(&self) -> Result<()> {
        let mut keys = self.keys.lock().unwrap_or_else(|p| p.into_inner());
        let mut packages = self.packages.lock().unwrap_or_else(|p| p.into_inner());
        keys.clear();
        packages.clear();
        for e in std::fs::read_dir(&self.dir)?.flatten() {
            let name = e.file_name();
            let id = name
                .to_str()
                .and_then(|n| n.strip_suffix(".json"))
                .and_then(|n| ObjectId::from_hex(n).ok());
            let old = e
                .metadata()
                .and_then(|m| m.modified())
                .is_ok_and(|t| t.elapsed().is_ok_and(|a| a > KEEP_FOR));
            match id {
                Some(id) if !old => {
                    if self
                        .get(&id)
                        .all()
                        .iter()
                        .any(|s| s.statement.subject == id)
                    {
                        packages.insert(id);
                    }
                    keys.insert(id);
                }
                _ => {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
        Ok(())
    }

    fn path(&self, key: &ObjectId) -> PathBuf {
        self.dir.join(format!("{key}.json"))
    }

    pub fn len(&self) -> usize {
        self.keys.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, key: &ObjectId) -> Statements {
        std::fs::read(self.path(key))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    /// Takes statements that belong under `key`. Refuses all if one does not, is not properly signed, or is private.
    pub fn put(&self, key: ObjectId, new: Vec<Signed>) -> Result<usize> {
        let fits = |s: &Signed| {
            s.statement.validate().is_ok()
                && s.statement.is_public()
                && s.statement.keys().contains(&key)
        };
        if new.is_empty() || !new.iter().all(fits) {
            return Err(Error::Store("statements that do not belong here".into()));
        }
        let mut keys = self.keys.lock().unwrap_or_else(|p| p.into_inner());
        let far = |k: &ObjectId| self.me.distance(k.as_bytes());
        if !keys.contains(&key) && keys.len() >= self.max_keys {
            let farthest = *keys.iter().max_by_key(|k| far(k)).expect("not empty");
            if far(&key) >= far(&farthest) {
                return Err(Error::Store("full".into()));
            }
            keys.remove(&farthest);
            self.packages
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&farthest);
            let _ = std::fs::remove_file(self.path(&farthest));
        }
        let package = new.iter().any(|s| s.statement.subject == key);
        let mut all = self.get(&key);
        let mut n = 0;
        for s in new {
            n += usize::from(all.add(s)?);
        }
        // written even when nothing is new: that is how it is renewed
        let tmp = self.dir.join(format!(".{key}.tmp"));
        std::fs::write(&tmp, serde_json::to_vec(&all)?)?;
        std::fs::rename(tmp, self.path(&key))?;
        keys.insert(key);
        if package {
            self.packages
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(key);
        }
        Ok(n)
    }

    /// Up to `most` packages, from `after` on and round to the beginning.
    pub fn packages(&self, after: ObjectId, most: usize) -> Vec<ObjectId> {
        let all = self.packages.lock().unwrap_or_else(|p| p.into_inner());
        all.range(after..)
            .chain(all.range(..after))
            .take(most)
            .copied()
            .collect()
    }

    /// What to answer a request for `key` with: the best supported statements, as many as fit.
    pub fn answer(&self, key: &ObjectId, own: Statements) -> Vec<u8> {
        let mut all = self.get(key);
        for s in own.all() {
            if s.statement.is_public() {
                let _ = all.add(s.clone());
            }
        }
        let mut list: Vec<&Signed> = all.all().iter().collect();
        list.sort_by_key(|s| std::cmp::Reverse(s.signatures.len()));
        let mut size = 2;
        list.retain(|s| {
            let n = serde_json::to_vec(s).map_or(usize::MAX, |v| v.len() + 1);
            let fits = size + n <= MAX_ANSWER;
            size += if fits { n } else { 0 };
            fits
        });
        serde_json::to_vec(&list).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_core::Keypair;
    use ws_core::origin::{Claim, Statement};

    fn named(subject: ObjectId, name: &str) -> Signed {
        let claim = Claim::Named {
            name: name.into(),
            revision: "1".into(),
            license: None,
        };
        Signed::new(Statement { subject, claim }, &Keypair::generate()).unwrap()
    }

    #[test]
    fn a_full_shelf_keeps_what_is_near_and_a_flood_from_afar_changes_nothing() {
        let d = tempfile::tempdir().unwrap();
        let me = NodeId([0; 32]);
        let shelf = Shelf::open(d.path(), me, 10).unwrap();
        let mut ids: Vec<ObjectId> = (0..200u32)
            .map(|i| ObjectId::of(&i.to_le_bytes()))
            .collect();
        for id in &ids {
            let _ = shelf.put(*id, vec![named(*id, "x")]);
        }
        ids.sort_by_key(|k| me.distance(k.as_bytes()));
        assert_eq!(shelf.len(), 10);
        assert!(ids[..10].iter().all(|k| !shelf.get(k).is_empty()));
        // the same after a restart
        let again = Shelf::open(d.path(), me, 10).unwrap();
        assert_eq!(again.len(), 10);
        // what belongs elsewhere is refused
        assert!(shelf.put(ids[0], vec![named(ids[1], "x")]).is_err());
        assert!(shelf.put(ids[0], vec![]).is_err());
    }

    #[test]
    fn answers_fit_a_frame_and_put_the_best_supported_first() {
        let d = tempfile::tempdir().unwrap();
        let shelf = Shelf::open(d.path(), NodeId([0; 32]), 10).unwrap();
        let id = ObjectId::of(b"m");
        shelf.put(id, vec![named(id, "once")]).unwrap();
        shelf.put(id, vec![named(id, "twice")]).unwrap();
        shelf.put(id, vec![named(id, "twice")]).unwrap();
        let v: Vec<Signed> =
            serde_json::from_slice(&shelf.answer(&id, Statements::default())).unwrap();
        assert_eq!((v.len(), v[0].signatures.len()), (2, 2));
    }
}
