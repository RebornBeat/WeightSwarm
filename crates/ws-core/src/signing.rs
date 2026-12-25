//! Manifest envelopes and Ed25519 signatures.
//!
//! Signatures cover `domain || root_id || card digest`, so they bind to the exact content and to what is said about it. An envelope may carry several signatures (curation committee).

use std::collections::BTreeSet;

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use rand_core::OsRng;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::manifest::Manifest;

const SIG_DOMAIN: &[u8] = b"weightswarm.signature.v2\0";

/// Public key as 32 raw bytes, hex-encoded in JSON.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct PublicKey(pub [u8; 32]);

impl PublicKey {
    pub fn to_hex(&self) -> String {
        hex::encode(self.0)
    }
    pub fn from_hex(s: &str) -> Result<Self> {
        let raw =
            hex::decode(s.trim()).map_err(|e| Error::Signature(format!("bad public key: {e}")))?;
        Ok(PublicKey(raw.try_into().map_err(|_| {
            Error::Signature("public key must be 32 bytes".into())
        })?))
    }
    fn verifying(&self) -> Result<VerifyingKey> {
        VerifyingKey::from_bytes(&self.0)
            .map_err(|e| Error::Signature(format!("invalid public key: {e}")))
    }
}

impl Serialize for PublicKey {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_hex())
    }
}
impl<'de> Deserialize<'de> for PublicKey {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        PublicKey::from_hex(&s).map_err(serde::de::Error::custom)
    }
}

/// A signing identity.
pub struct Keypair {
    signing: SigningKey,
}

impl Keypair {
    pub fn generate() -> Self {
        Keypair {
            signing: SigningKey::generate(&mut OsRng),
        }
    }

    pub fn from_secret_hex(s: &str) -> Result<Self> {
        let raw =
            hex::decode(s.trim()).map_err(|e| Error::Signature(format!("bad secret key: {e}")))?;
        let arr: [u8; 32] = raw
            .try_into()
            .map_err(|_| Error::Signature("secret key must be 32 bytes".into()))?;
        Ok(Keypair {
            signing: SigningKey::from_bytes(&arr),
        })
    }

    pub fn secret_hex(&self) -> String {
        hex::encode(self.signing.to_bytes())
    }

    pub fn public(&self) -> PublicKey {
        PublicKey(self.signing.verifying_key().to_bytes())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignatureEntry {
    pub key: PublicKey,
    /// 64-byte Ed25519 signature, hex.
    pub signature: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Envelope {
    pub manifest: Manifest,
    #[serde(default)]
    pub signatures: Vec<SignatureEntry>,
}

fn signed_message(domain: &[u8], root: &ObjectId) -> Vec<u8> {
    let mut m = Vec::with_capacity(domain.len() + 32);
    m.extend_from_slice(domain);
    m.extend_from_slice(root.as_bytes());
    m
}

/// Signs `digest` under a caller-chosen domain separator (use a distinct
/// domain per document type so signatures cannot be replayed across types).
pub fn sign_digest(key: &Keypair, domain: &[u8], digest: &ObjectId) -> SignatureEntry {
    let sig = key.signing.sign(&signed_message(domain, digest));
    SignatureEntry {
        key: key.public(),
        signature: hex::encode(sig.to_bytes()),
    }
}

/// The distinct keys among `entries` that validly signed `digest` under `domain`.
pub fn valid_signers_of(
    domain: &[u8],
    digest: &ObjectId,
    entries: &[SignatureEntry],
) -> BTreeSet<PublicKey> {
    let msg = signed_message(domain, digest);
    let mut out = BTreeSet::new();
    for entry in entries {
        let Ok(raw) = hex::decode(&entry.signature) else {
            continue;
        };
        let Ok(arr) = <[u8; 64]>::try_from(raw) else {
            continue;
        };
        let sig = Signature::from_bytes(&arr);
        if let Ok(vk) = entry.key.verifying()
            && vk.verify(&msg, &sig).is_ok()
        {
            out.insert(entry.key);
        }
    }
    out
}

impl Envelope {
    pub fn unsigned(manifest: Manifest) -> Self {
        Envelope {
            manifest,
            signatures: Vec::new(),
        }
    }

    pub fn root_id(&self) -> Result<ObjectId> {
        self.manifest.root_id()
    }

    /// What signatures sign.
    fn signed(&self) -> Result<ObjectId> {
        let card = self.manifest.card_digest()?;
        Ok(ObjectId::of(
            &[self.root_id()?.as_bytes().as_slice(), card.as_bytes()].concat(),
        ))
    }

    /// Adds (or replaces) this key's signature.
    pub fn sign(&mut self, key: &Keypair) -> Result<()> {
        let entry = sign_digest(key, SIG_DOMAIN, &self.signed()?);
        self.signatures.retain(|s| s.key != entry.key);
        self.signatures.push(entry);
        Ok(())
    }

    /// Returns the set of distinct keys with a valid signature over this
    /// manifest, regardless of trust.
    pub fn valid_signers(&self) -> Result<BTreeSet<PublicKey>> {
        Ok(valid_signers_of(
            SIG_DOMAIN,
            &self.signed()?,
            &self.signatures,
        ))
    }

    /// Succeeds when at least `threshold` distinct keys from `trusted` signed.
    pub fn verify_trusted(
        &self,
        trusted: &[PublicKey],
        threshold: usize,
    ) -> Result<Vec<PublicKey>> {
        let valid = self.valid_signers()?;
        let good: Vec<PublicKey> = valid.into_iter().filter(|k| trusted.contains(k)).collect();
        if threshold == 0 || good.len() < threshold {
            return Err(Error::Signature(format!(
                "{} trusted signature(s) valid, {} required",
                good.len(),
                threshold.max(1)
            )));
        }
        Ok(good)
    }

    pub fn to_json(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec_pretty(self)?)
    }

    /// Parses and structurally validates an envelope.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let env: Envelope = serde_json::from_slice(bytes)?;
        env.manifest.validate()?;
        Ok(env)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{Architecture, FileKind, Provenance, SCHEMA_VERSION};

    fn manifest() -> Manifest {
        Manifest {
            schema: SCHEMA_VERSION,
            name: "m".into(),
            revision: "1".into(),
            license: None,
            architecture: Architecture::default(),
            base: None,
            files: vec![crate::manifest::FileEntry {
                path: "a.bin".into(),
                kind: FileKind::Opaque,
                size: 0,
                blake3: ObjectId::of(b""),
                chunks: vec![],
                metadata: Default::default(),
            }],
            tensors: vec![],
            provenance: Provenance {
                source: None,
                tool: "t".into(),
                created_unix: 0,
            },
        }
    }

    #[test]
    fn sign_verify_roundtrip() {
        let k = Keypair::generate();
        let mut env = Envelope::unsigned(manifest());
        env.sign(&k).unwrap();
        env.sign(&k).unwrap(); // replaces, not duplicates
        assert_eq!(env.signatures.len(), 1);
        assert!(env.verify_trusted(&[k.public()], 1).is_ok());
        let parsed = Envelope::from_json(&env.to_json().unwrap()).unwrap();
        assert_eq!(parsed, env);
        assert!(parsed.verify_trusted(&[k.public()], 1).is_ok());
    }

    #[test]
    fn untrusted_or_tampered_fails() {
        let k = Keypair::generate();
        let other = Keypair::generate();
        let mut env = Envelope::unsigned(manifest());
        env.sign(&k).unwrap();
        assert!(env.verify_trusted(&[other.public()], 1).is_err());
        assert!(env.verify_trusted(&[k.public()], 0).is_err());
        let mut tampered = env.clone();
        tampered.manifest.revision = "2".into();
        assert!(tampered.verify_trusted(&[k.public()], 1).is_err());
    }

    #[test]
    fn threshold_counts_distinct_trusted_keys() {
        let a = Keypair::generate();
        let b = Keypair::generate();
        let mut env = Envelope::unsigned(manifest());
        env.sign(&a).unwrap();
        assert!(env.verify_trusted(&[a.public(), b.public()], 2).is_err());
        env.sign(&b).unwrap();
        assert_eq!(
            env.verify_trusted(&[a.public(), b.public()], 2)
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn secret_key_roundtrip() {
        let k = Keypair::generate();
        let k2 = Keypair::from_secret_hex(&k.secret_hex()).unwrap();
        assert_eq!(k.public(), k2.public());
        assert!(Keypair::from_secret_hex("00").is_err());
    }
}
