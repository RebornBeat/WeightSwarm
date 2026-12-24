//! Node identity. A node is its Ed25519 key; its [`NodeId`] is the BLAKE3
//! hash of the public key. Each node presents a self-signed TLS certificate
//! over that key, so a TLS handshake authenticates the NodeId — no CA.

use std::fmt;
use std::sync::Arc;

use ed25519_dalek::SigningKey;
use ed25519_dalek::pkcs8::EncodePrivateKey;
use rand_core::OsRng;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{CryptoProvider, WebPkiSupportedAlgorithms};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::{DigitallySignedStruct, DistinguishedName, SignatureScheme};
use serde::{Deserialize, Serialize};

use crate::{Error, Result};

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NodeId(pub [u8; 32]);

impl NodeId {
    pub fn from_public_key(pk: &[u8; 32]) -> Self {
        NodeId(*blake3::hash(pk).as_bytes())
    }
    pub fn to_hex(&self) -> String {
        hex::encode(self.0)
    }
    pub fn from_hex(s: &str) -> Result<NodeId> {
        let b = hex::decode(s.trim()).map_err(|e| Error::Identity(format!("node id: {e}")))?;
        let b: [u8; 32] = b
            .try_into()
            .map_err(|_| Error::Identity("a node id is 64 hexadecimal digits".into()))?;
        Ok(NodeId(b))
    }
    pub fn short(&self) -> String {
        hex::encode(&self.0[..4])
    }
    /// XOR distance (Kademlia metric).
    pub fn distance(&self, other: &[u8; 32]) -> [u8; 32] {
        let mut d = [0u8; 32];
        for (i, b) in d.iter_mut().enumerate() {
            *b = self.0[i] ^ other[i];
        }
        d
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}
impl fmt::Debug for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NodeId({})", self.short())
    }
}

/// A node's long-term identity and its TLS credentials.
#[derive(Clone)]
pub struct Identity {
    signing: SigningKey,
    pub id: NodeId,
    cert: CertificateDer<'static>,
    key_der: Vec<u8>,
}

impl Identity {
    pub fn generate() -> Result<Self> {
        Self::from_signing_key(SigningKey::generate(&mut OsRng))
    }

    pub fn from_secret_hex(s: &str) -> Result<Self> {
        let raw = hex::decode(s.trim()).map_err(|e| Error::Identity(format!("bad secret: {e}")))?;
        let arr: [u8; 32] = raw
            .try_into()
            .map_err(|_| Error::Identity("secret must be 32 bytes".into()))?;
        Self::from_signing_key(SigningKey::from_bytes(&arr))
    }

    pub fn secret_hex(&self) -> String {
        hex::encode(self.signing.to_bytes())
    }

    /// Signs with the node key (Ed25519). Used for invite credentials.
    pub fn sign(&self, msg: &[u8]) -> [u8; 64] {
        use ed25519_dalek::Signer;
        self.signing.sign(msg).to_bytes()
    }

    pub fn public_key(&self) -> [u8; 32] {
        self.signing.verifying_key().to_bytes()
    }

    fn from_signing_key(signing: SigningKey) -> Result<Self> {
        let pkcs8 = signing
            .to_pkcs8_der()
            .map_err(|e| Error::Identity(e.to_string()))?;
        let key_der = pkcs8.as_bytes().to_vec();
        let kp = rcgen::KeyPair::try_from(key_der.as_slice())
            .map_err(|e| Error::Identity(e.to_string()))?;
        let mut params = rcgen::CertificateParams::new(vec!["weightswarm.node".to_string()])
            .map_err(|e| Error::Identity(e.to_string()))?;
        params.not_before = rcgen::date_time_ymd(2020, 1, 1);
        params.not_after = rcgen::date_time_ymd(2100, 1, 1);
        let cert = params
            .self_signed(&kp)
            .map_err(|e| Error::Identity(e.to_string()))?;
        let id = NodeId::from_public_key(&signing.verifying_key().to_bytes());
        Ok(Identity {
            signing,
            id,
            cert: cert.der().clone(),
            key_der,
        })
    }

    pub(crate) fn cert_chain(&self) -> Vec<CertificateDer<'static>> {
        vec![self.cert.clone()]
    }
    pub(crate) fn private_key(&self) -> PrivateKeyDer<'static> {
        PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(self.key_der.clone()))
    }
}

/// Extracts the NodeId authenticated by a peer's certificate.
pub fn node_id_of_cert(cert: &CertificateDer<'_>) -> Result<NodeId> {
    let (_, parsed) = x509_parser::parse_x509_certificate(cert.as_ref())
        .map_err(|e| Error::Identity(format!("bad certificate: {e}")))?;
    let spki = &parsed.tbs_certificate.subject_pki;
    let raw = spki.subject_public_key.data.as_ref();
    let pk: [u8; 32] = raw
        .try_into()
        .map_err(|_| Error::Identity("peer key is not Ed25519".into()))?;
    Ok(NodeId::from_public_key(&pk))
}

// The ring provider's `default_provider` is deprecated only for lacking
// post-quantum key exchange; node identities here are pinned Ed25519 keys.
#[allow(deprecated)]
pub(crate) fn provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

#[allow(deprecated)]
fn algs() -> WebPkiSupportedAlgorithms {
    rustls::crypto::ring::default_provider().signature_verification_algorithms
}

/// Accepts any certificate whose key hashes to `expected` (or any, when
/// `expected` is `None`), and verifies handshake signatures with that key.
#[derive(Debug)]
pub(crate) struct PeerVerifier {
    pub expected: Option<NodeId>,
}

impl ServerCertVerifier for PeerVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        _: UnixTime,
    ) -> std::result::Result<ServerCertVerified, rustls::Error> {
        let id = node_id_of_cert(end_entity).map_err(|e| rustls::Error::General(e.to_string()))?;
        match self.expected {
            Some(exp) if exp != id => Err(rustls::Error::General(format!(
                "peer identity {id:?} is not the expected {exp:?}"
            ))),
            _ => Ok(ServerCertVerified::assertion()),
        }
    }
    fn verify_tls12_signature(
        &self,
        m: &[u8],
        c: &CertificateDer<'_>,
        d: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(m, c, d, &algs())
    }
    fn verify_tls13_signature(
        &self,
        m: &[u8],
        c: &CertificateDer<'_>,
        d: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(m, c, d, &algs())
    }
    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        algs().supported_schemes()
    }
}

#[derive(Debug)]
pub(crate) struct AnyClient;

impl ClientCertVerifier for AnyClient {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }
    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: UnixTime,
    ) -> std::result::Result<ClientCertVerified, rustls::Error> {
        node_id_of_cert(end_entity).map_err(|e| rustls::Error::General(e.to_string()))?;
        Ok(ClientCertVerified::assertion())
    }
    fn verify_tls12_signature(
        &self,
        m: &[u8],
        c: &CertificateDer<'_>,
        d: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(m, c, d, &algs())
    }
    fn verify_tls13_signature(
        &self,
        m: &[u8],
        c: &CertificateDer<'_>,
        d: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(m, c, d, &algs())
    }
    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        algs().supported_schemes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_is_stable_and_cert_binds_key() {
        let a = Identity::generate().unwrap();
        let again = Identity::from_secret_hex(&a.secret_hex()).unwrap();
        assert_eq!(a.id, again.id);
        assert_eq!(node_id_of_cert(&a.cert_chain()[0]).unwrap(), a.id);
        let b = Identity::generate().unwrap();
        assert_ne!(a.id, b.id);
        assert!(Identity::from_secret_hex("zz").is_err());
    }

    #[test]
    fn xor_distance_is_symmetric_and_zero_for_self() {
        let a = Identity::generate().unwrap().id;
        let b = Identity::generate().unwrap().id;
        assert_eq!(a.distance(&b.0), b.distance(&a.0));
        assert_eq!(a.distance(&a.0), [0u8; 32]);
    }
}
