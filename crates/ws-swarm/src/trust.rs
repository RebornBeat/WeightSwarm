//! Invite-tree credentials. Identity is anchored in the launch waitlist: a
//! root authority issues credentials to the first cohort, and any holder may
//! delegate to others. A credential proves lineage, never merit — standing
//! is still earned by service — but a fresh identity without lineage starts
//! with the smallest allowance, so minting identities is not free.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use ws_core::signing::PublicKey;
use ws_net::{Identity, NodeId};

const CRED_DOMAIN: &[u8] = b"weightswarm.credential.v1\0";
pub const MAX_DEPTH: usize = 6;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Credential {
    pub invitee: NodeId,
    /// Public key of the issuer (a root authority key or a node key).
    pub issuer: [u8; 32],
    pub issued_unix: u64,
    pub expires_unix: u64,
    pub signature: Vec<u8>,
    /// The issuer's own credential; `None` for credentials issued by a root.
    pub parent: Option<Box<Credential>>,
}

fn message(invitee: &NodeId, issuer: &[u8; 32], issued: u64, expires: u64) -> Vec<u8> {
    let mut m = CRED_DOMAIN.to_vec();
    m.extend_from_slice(&invitee.0);
    m.extend_from_slice(issuer);
    m.extend_from_slice(&issued.to_le_bytes());
    m.extend_from_slice(&expires.to_le_bytes());
    m
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum CredentialError {
    #[error("credential is for a different node")]
    WrongInvitee,
    #[error("credential chain is too deep")]
    TooDeep,
    #[error("credential expired")]
    Expired,
    #[error("bad signature")]
    BadSignature,
    #[error("chain is broken: parent was not issued to this issuer")]
    BrokenChain,
    #[error("root issuer is not trusted")]
    UntrustedRoot,
    #[error("an issuer in the chain was revoked")]
    Revoked,
    #[error("malformed credential")]
    Malformed,
}

fn verify_sig(pk: &[u8; 32], msg: &[u8], sig: &[u8]) -> bool {
    use ed25519_dalek::{Signature, Verifier, VerifyingKey};
    let Ok(vk) = VerifyingKey::from_bytes(pk) else {
        return false;
    };
    let Ok(arr) = <[u8; 64]>::try_from(sig) else {
        return false;
    };
    vk.verify(msg, &Signature::from_bytes(&arr)).is_ok()
}

impl Credential {
    /// Issued by a root authority (the launch operator).
    pub fn issue_root(
        root: &ws_core::Keypair,
        invitee: NodeId,
        now: u64,
        ttl_secs: u64,
    ) -> Credential {
        use ed25519_dalek::{Signer, SigningKey};
        let sk = SigningKey::from_bytes(
            &hex::decode(root.secret_hex())
                .expect("hex")
                .try_into()
                .expect("32 bytes"),
        );
        let issuer = root.public().0;
        let expires = now + ttl_secs;
        let signature = sk
            .sign(&message(&invitee, &issuer, now, expires))
            .to_bytes()
            .to_vec();
        Credential {
            invitee,
            issuer,
            issued_unix: now,
            expires_unix: expires,
            signature,
            parent: None,
        }
    }

    /// `holder` (who owns `own`) invites `invitee`.
    pub fn delegate(
        holder: &Identity,
        own: &Credential,
        invitee: NodeId,
        now: u64,
        ttl_secs: u64,
    ) -> Credential {
        let issuer = holder.public_key();
        // never outlive the credential it derives from
        let expires = (now + ttl_secs).min(own.expires_unix);
        let signature = holder
            .sign(&message(&invitee, &issuer, now, expires))
            .to_vec();
        Credential {
            invitee,
            issuer,
            issued_unix: now,
            expires_unix: expires,
            signature,
            parent: Some(Box::new(own.clone())),
        }
    }

    pub fn depth(&self) -> usize {
        1 + self.parent.as_ref().map_or(0, |p| p.depth())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        postcard::to_stdvec(self).expect("credential serialises")
    }

    pub fn from_bytes(b: &[u8]) -> Result<Credential, CredentialError> {
        postcard::from_bytes(b).map_err(|_| CredentialError::Malformed)
    }

    /// Validates the whole chain for `presenter`. Returns its depth.
    pub fn verify(
        &self,
        presenter: &NodeId,
        roots: &[PublicKey],
        revoked: &HashSet<NodeId>,
        now: u64,
    ) -> Result<usize, CredentialError> {
        if self.invitee != *presenter {
            return Err(CredentialError::WrongInvitee);
        }
        let mut cur = self;
        let mut depth = 0;
        loop {
            depth += 1;
            if depth > MAX_DEPTH {
                return Err(CredentialError::TooDeep);
            }
            if now >= cur.expires_unix || cur.issued_unix > now + 300 {
                return Err(CredentialError::Expired);
            }
            if !verify_sig(
                &cur.issuer,
                &message(&cur.invitee, &cur.issuer, cur.issued_unix, cur.expires_unix),
                &cur.signature,
            ) {
                return Err(CredentialError::BadSignature);
            }
            match &cur.parent {
                None => {
                    return if roots.iter().any(|r| r.0 == cur.issuer) {
                        Ok(depth)
                    } else {
                        Err(CredentialError::UntrustedRoot)
                    };
                }
                Some(parent) => {
                    let issuer_node = NodeId::from_public_key(&cur.issuer);
                    if parent.invitee != issuer_node {
                        return Err(CredentialError::BrokenChain);
                    }
                    if revoked.contains(&issuer_node) {
                        return Err(CredentialError::Revoked);
                    }
                    cur = parent;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> (ws_core::Keypair, Identity, Identity, Identity) {
        (
            ws_core::Keypair::generate(),
            Identity::generate().unwrap(),
            Identity::generate().unwrap(),
            Identity::generate().unwrap(),
        )
    }

    #[test]
    fn root_and_delegated_chains_verify() {
        let (root, a, b, c) = setup();
        let roots = [root.public()];
        let none = HashSet::new();
        let ca = Credential::issue_root(&root, a.id, 1000, 10_000);
        assert_eq!(ca.verify(&a.id, &roots, &none, 1500), Ok(1));
        let cb = Credential::delegate(&a, &ca, b.id, 1100, 5000);
        assert_eq!(cb.verify(&b.id, &roots, &none, 1500), Ok(2));
        let cc = Credential::delegate(&b, &cb, c.id, 1200, 999_999);
        assert_eq!(cc.verify(&c.id, &roots, &none, 1500), Ok(3));
        assert!(
            cc.expires_unix <= cb.expires_unix,
            "delegation cannot outlive its parent"
        );
        assert_eq!(Credential::from_bytes(&cc.to_bytes()).unwrap(), cc);
    }

    #[test]
    fn rejects_forgery_theft_expiry_and_revocation() {
        let (root, a, b, c) = setup();
        let roots = [root.public()];
        let none = HashSet::new();
        let ca = Credential::issue_root(&root, a.id, 1000, 10_000);
        // someone else presenting a's credential
        assert_eq!(
            ca.verify(&b.id, &roots, &none, 1500),
            Err(CredentialError::WrongInvitee)
        );
        // unknown root
        let other = ws_core::Keypair::generate();
        assert_eq!(
            ca.verify(&a.id, &[other.public()], &none, 1500),
            Err(CredentialError::UntrustedRoot)
        );
        // tampered field
        let mut forged = ca.clone();
        forged.expires_unix += 1_000_000;
        assert_eq!(
            forged.verify(&a.id, &roots, &none, 1500),
            Err(CredentialError::BadSignature)
        );
        // expired
        assert_eq!(
            ca.verify(&a.id, &roots, &none, 20_000),
            Err(CredentialError::Expired)
        );
        // delegation from a node that does not hold the parent credential
        let cb = Credential::delegate(&a, &ca, b.id, 1100, 5000);
        let mut spliced = Credential::delegate(&c, &ca, b.id, 1100, 5000);
        assert_eq!(
            spliced.verify(&b.id, &roots, &none, 1500),
            Err(CredentialError::BrokenChain)
        );
        spliced.parent = cb.parent.clone();
        assert!(spliced.verify(&b.id, &roots, &none, 1500).is_err());
        // revoked issuer invalidates everything it vouched for
        let revoked: HashSet<_> = [a.id].into_iter().collect();
        assert_eq!(
            cb.verify(&b.id, &roots, &revoked, 1500),
            Err(CredentialError::Revoked)
        );
        assert!(Credential::from_bytes(b"junk").is_err());
    }

    #[test]
    fn depth_is_capped() {
        let root = ws_core::Keypair::generate();
        let ids: Vec<Identity> = (0..8).map(|_| Identity::generate().unwrap()).collect();
        let mut cred = Credential::issue_root(&root, ids[0].id, 1000, 100_000);
        for i in 1..8 {
            cred = Credential::delegate(&ids[i - 1], &cred, ids[i].id, 1000, 100_000);
        }
        assert_eq!(
            cred.verify(&ids[7].id, &[root.public()], &HashSet::new(), 1500),
            Err(CredentialError::TooDeep)
        );
    }
}
