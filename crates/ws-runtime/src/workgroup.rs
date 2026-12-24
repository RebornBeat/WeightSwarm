//! Sharing finished context between a few machines that trust each other (lever 106).
//!
//! Every member serves the same model. When a prompt begins with text another member has already worked through, its keys and
//! values are fetched over the local network if that is faster than computing them here ([`ws_kv::workgroup`]). The members
//! hold one secret key; everything between them is encrypted and authenticated with it, and only private addresses are
//! accepted, because context is what users wrote. Blocks are named by hashes that include the model, the format, the way
//! the server was set up and the request's `cache_salt`, so nothing is shared across those.
//!
//! A member that is slow, gone or wrong costs time, never correctness: the engine computes whatever did not arrive.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use ring::aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce, UnboundKey};
use ring::rand::{SecureRandom, SystemRandom};
use ws_core::ObjectId;
use ws_kv::workgroup::{Costs, Directory, worth_fetching};
use ws_kv::{BlockHash, CacheScope, chain_hashes};

use crate::kv::BLOCK;
use crate::spill::Held;

const LIST: u8 = 1;
const GET: u8 = 2;
/// Hashes one member tells another about.
const LISTED: usize = 8192;
const POLL: Duration = Duration::from_secs(2);
const PATIENCE: Duration = Duration::from_secs(5);
/// Fetched blocks nobody asked for are dropped after this.
const KEPT: Duration = Duration::from_secs(60);
const MOST_RESPONSE: usize = 1 << 30;

#[derive(Clone, Debug)]
pub struct GroupConfig {
    /// Where this member answers the others.
    pub listen: SocketAddr,
    pub peers: Vec<SocketAddr>,
    pub key: [u8; 32],
    /// Everything that decides the numbers in a block: model, quantization, adapter, and so on.
    pub identity: ObjectId,
}

/// A few counters for the metrics page and the tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupStats {
    pub fetched_blocks: u64,
    pub fetched_bytes: u64,
    pub served_blocks: u64,
    /// Prompts where another member had more, but computing was expected to be faster.
    pub declined: u64,
}

struct Pace {
    bytes_per_s: f64,
    rtt_s: f64,
    prefill_tokens_per_s: f64,
}

pub struct Group {
    key: LessSafeKey,
    identity: ObjectId,
    peers: Vec<SocketAddr>,
    addr: SocketAddr,
    directory: Mutex<Directory>,
    /// What the engine holds, as long as it holds it.
    published: Mutex<HashMap<BlockHash, Weak<Held>>>,
    inbox: Mutex<HashMap<BlockHash, (Vec<u8>, Instant)>>,
    pace: Mutex<Pace>,
    stats: Mutex<GroupStats>,
}

impl std::fmt::Debug for Group {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Group({} with {:?})", self.addr, self.peers)
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn bad(m: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string())
}

/// Whether an address belongs to a private network or this machine.
pub fn private(ip: IpAddr) -> bool {
    match ip.to_canonical() {
        IpAddr::V4(a) => a.is_private() || a.is_loopback() || a.is_link_local(),
        IpAddr::V6(a) => a.is_loopback() || a.is_unique_local() || a.is_unicast_link_local(),
    }
}

impl Group {
    /// Starts answering the others and asking them what they hold. The threads end when the group is dropped.
    pub fn start(cfg: GroupConfig) -> std::io::Result<Arc<Group>> {
        if let Some(p) = cfg.peers.iter().find(|p| !private(p.ip())) {
            return Err(bad(&format!("{p} is not on a private network")));
        }
        let listen = cfg.listen.ip();
        if !private(listen) {
            return Err(bad(&format!(
                "a workgroup listens on one private address of this machine, not on {listen}"
            )));
        }
        let listener = TcpListener::bind(cfg.listen)?;
        let key = UnboundKey::new(&CHACHA20_POLY1305, &cfg.key).map_err(|_| bad("bad key"))?;
        let g = Arc::new(Group {
            key: LessSafeKey::new(key),
            identity: cfg.identity,
            peers: cfg.peers,
            addr: listener.local_addr()?,
            directory: Mutex::new(Directory::new(POLL * 5)),
            published: Mutex::default(),
            inbox: Mutex::default(),
            pace: Mutex::new(Pace {
                bytes_per_s: 100e6, // gigabit, until measured
                rtt_s: 0.001,
                prefill_tokens_per_s: 0.0,
            }),
            stats: Mutex::default(),
        });
        listener.set_nonblocking(true)?;
        let weak = Arc::downgrade(&g);
        std::thread::spawn(move || {
            let open = Arc::new(());
            loop {
                let Some(g) = weak.upgrade() else { return };
                match listener.accept() {
                    // a handful of members with one question at a time each
                    Ok((s, from)) if private(from.ip()) && Arc::strong_count(&open) <= 32 => {
                        let token = open.clone();
                        std::thread::spawn(move || {
                            let _token = token;
                            if let Err(e) = g.answer(s) {
                                tracing::debug!("workgroup request from {from}: {e}");
                            }
                        });
                    }
                    Ok(_) => {}
                    Err(_) => {
                        drop(g);
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
            }
        });
        for peer in g.peers.clone() {
            let weak = Arc::downgrade(&g);
            std::thread::spawn(move || {
                while let Some(g) = weak.upgrade() {
                    g.ask_what(peer);
                    drop(g);
                    std::thread::sleep(POLL);
                }
            });
        }
        Ok(g)
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn stats(&self) -> GroupStats {
        *lock(&self.stats)
    }

    /// The scope the engine of this server labels its blocks with.
    pub(crate) fn scope(&self, kv_format: String) -> CacheScope {
        CacheScope {
            model: self.identity,
            tokenizer: self.identity,
            adapter: None,
            positional: String::new(),
            template: String::new(),
            kv_format,
            security_salt: [0; 16],
        }
    }

    // ── what the engine does ──

    pub(crate) fn publish(&self, hash: BlockHash, block: &Arc<Held>) {
        lock(&self.published).insert(hash, Arc::downgrade(block));
    }

    /// Forgets blocks the engine has dropped.
    pub(crate) fn tidy(&self) {
        lock(&self.published).retain(|_, b| b.strong_count() > 0);
        lock(&self.inbox).retain(|_, (_, at)| at.elapsed() < KEPT);
    }

    pub(crate) fn prefill_speed(&self, tokens_per_s: f64) {
        lock(&self.pace).prefill_tokens_per_s = tokens_per_s;
    }

    pub(crate) fn has_mail(&self, hash: &BlockHash) -> bool {
        lock(&self.inbox).contains_key(hash)
    }

    pub(crate) fn take(&self, hash: &BlockHash) -> Option<Vec<u8>> {
        lock(&self.inbox).remove(hash).map(|(b, _)| b)
    }

    // ── what a request does before it is queued ──

    /// Fetches the beginning of `prompt` from the member that holds most of it, if that beats computing it here. Blocks
    /// for as long as that takes, at most a few seconds. `bytes_per_block` is the size of one block of keys and values.
    pub fn prefetch(&self, scope: &CacheScope, prompt: &[u32], bytes_per_block: u64) {
        // the numbers of pictures mean something else on every machine
        let own = prompt.iter().position(|t| *t >= crate::vision::IMAGE_BASE);
        let prompt = &prompt[..own.unwrap_or(prompt.len())];
        // the last token is always fed, so its block cannot be used
        let chain = chain_hashes(scope, &prompt[..prompt.len().saturating_sub(1)], BLOCK);
        let here = {
            let p = lock(&self.published);
            chain
                .iter()
                .take_while(|h| p.get(*h).is_some_and(|b| b.strong_count() > 0))
                .count()
        };
        let Some(found) = lock(&self.directory).longest_prefix(&chain, "") else {
            return;
        };
        let missing = found.blocks.saturating_sub(here);
        let worth = {
            let p = lock(&self.pace);
            // before the first measurement there is no reason to think this machine slow
            p.prefill_tokens_per_s > 0.0
                && worth_fetching(
                    missing,
                    &Costs {
                        block_tokens: BLOCK,
                        kv_bytes_per_token: bytes_per_block / BLOCK as u64,
                        link_bytes_per_s: p.bytes_per_s,
                        link_rtt_s: p.rtt_s,
                        prefill_tokens_per_s: p.prefill_tokens_per_s,
                    },
                )
        };
        if !worth {
            if missing > 0 {
                lock(&self.stats).declined += 1;
            }
            return;
        }
        let Ok(peer) = found.peer.parse::<SocketAddr>() else {
            return;
        };
        let want = &chain[here..here + missing];
        match self.fetch(peer, want, bytes_per_block) {
            Ok(n) => tracing::debug!("{n} of {missing} blocks fetched from {peer}"),
            Err(e) => {
                tracing::warn!("workgroup member {peer}: {e}");
                lock(&self.directory).forget_peer(&found.peer);
            }
        }
    }

    fn fetch(
        &self,
        peer: SocketAddr,
        want: &[BlockHash],
        bytes_per_block: u64,
    ) -> std::io::Result<usize> {
        let started = Instant::now();
        let limit = want.len() as u64 * (bytes_per_block + 8);
        let limit = usize::try_from(limit).unwrap_or(usize::MAX);
        let r = self.ask(peer, GET, &want.concat(), limit)?;
        let mut rest = r.as_slice();
        let mut got = 0;
        for h in want {
            let Some((len, tail)) = rest.split_first_chunk::<8>() else {
                break;
            };
            let len = usize::try_from(u64::from_le_bytes(*len)).map_err(|_| bad("length"))?;
            let (block, tail) = tail.split_at_checked(len).ok_or_else(|| bad("cut short"))?;
            lock(&self.inbox).insert(*h, (block.to_vec(), Instant::now()));
            rest = tail;
            got += 1;
        }
        let secs = started.elapsed().as_secs_f64().max(1e-6);
        if got > 0 {
            let mut p = lock(&self.pace);
            p.bytes_per_s = p.bytes_per_s * 0.7 + r.len() as f64 / secs * 0.3;
            let mut s = lock(&self.stats);
            s.fetched_blocks += got as u64;
            s.fetched_bytes += r.len() as u64;
        }
        Ok(got)
    }

    fn ask_what(&self, peer: SocketAddr) {
        let started = Instant::now();
        let name = peer.to_string();
        let r = self.ask(peer, LIST, &[], LISTED * 32);
        let mut d = lock(&self.directory);
        // what it dropped since is no longer listed
        d.forget_peer(&name);
        d.purge_expired();
        if let Ok(list) = r {
            d.advertise(&name, list.as_chunks::<32>().0);
            drop(d);
            let mut p = lock(&self.pace);
            p.rtt_s = p.rtt_s * 0.7 + started.elapsed().as_secs_f64() * 0.3;
        }
    }

    // ── the wire: one question and one answer per connection ──

    fn ask(&self, peer: SocketAddr, op: u8, body: &[u8], limit: usize) -> std::io::Result<Vec<u8>> {
        let mut s = TcpStream::connect_timeout(&peer, Duration::from_millis(500))?;
        s.set_read_timeout(Some(PATIENCE))?;
        s.set_write_timeout(Some(PATIENCE))?;
        s.set_nodelay(true)?;
        // the answer must carry this question's number, so an old one cannot be passed off as new
        let mut q = [0u8; 16];
        fill(&mut q)?;
        let mut m = q.to_vec();
        m.push(op);
        m.extend_from_slice(self.identity.as_bytes());
        m.extend_from_slice(body);
        self.send(&mut s, b"question", m)?;
        self.receive(&mut s, &answer_to(&q), limit.min(MOST_RESPONSE))
    }

    fn answer(&self, mut s: TcpStream) -> std::io::Result<()> {
        s.set_nonblocking(false)?;
        s.set_read_timeout(Some(PATIENCE))?;
        s.set_write_timeout(Some(PATIENCE))?;
        let m = self.receive(&mut s, b"question", 64 + LISTED * 32)?;
        let (q, rest) = m
            .split_first_chunk::<16>()
            .ok_or_else(|| bad("too short"))?;
        let (op, rest) = rest.split_first().ok_or_else(|| bad("too short"))?;
        let (id, body) = rest
            .split_first_chunk::<32>()
            .ok_or_else(|| bad("too short"))?;
        let mut out = Vec::new();
        // a member that serves another model gets an empty answer
        if id == self.identity.as_bytes() {
            match *op {
                LIST => {
                    let p = lock(&self.published);
                    let live = p.iter().filter(|(_, b)| b.strong_count() > 0);
                    live.take(LISTED)
                        .for_each(|(h, _)| out.extend_from_slice(h));
                }
                GET => {
                    let mut n = 0;
                    for h in body.as_chunks::<32>().0 {
                        let held = lock(&self.published).get(h).and_then(Weak::upgrade);
                        let Some(bytes) = held.and_then(|b| b.bytes()) else {
                            break;
                        };
                        if out.len() + bytes.len() + 8 > MOST_RESPONSE {
                            break;
                        }
                        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
                        out.extend_from_slice(&bytes);
                        n += 1;
                    }
                    lock(&self.stats).served_blocks += n;
                }
                _ => return Err(bad("unknown question")),
            }
        }
        self.send(&mut s, &answer_to(q), out)
    }

    fn send(&self, s: &mut TcpStream, about: &[u8], mut m: Vec<u8>) -> std::io::Result<()> {
        let mut nonce = [0u8; 12];
        fill(&mut nonce)?;
        self.key
            .seal_in_place_append_tag(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(about),
                &mut m,
            )
            .map_err(|_| bad("could not encrypt"))?;
        s.write_all(&(m.len() as u64).to_le_bytes())?;
        s.write_all(&nonce)?;
        s.write_all(&m)
    }

    fn receive(&self, s: &mut TcpStream, about: &[u8], limit: usize) -> std::io::Result<Vec<u8>> {
        let (mut len, mut nonce) = ([0u8; 8], [0u8; 12]);
        s.read_exact(&mut len)?;
        s.read_exact(&mut nonce)?;
        let len = u64::from_le_bytes(len);
        if len > limit as u64 + 16 {
            return Err(bad("longer than anything asked for"));
        }
        let mut m = Vec::new();
        // grows with what arrives, not with what is announced
        s.take(len).read_to_end(&mut m)?;
        let n = self
            .key
            .open_in_place(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(about),
                &mut m,
            )
            .map_err(|_| bad("not from a member of this group (is the key the same?)"))?
            .len();
        m.truncate(n);
        Ok(m)
    }
}

/// The secret in this file (64 hexadecimal digits), and whether it had to be made.
pub fn key_file(path: &std::path::Path) -> std::io::Result<([u8; 32], bool)> {
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    match o.open(path) {
        Ok(mut f) => {
            let mut key = [0u8; 32];
            fill(&mut key)?;
            let text: String = key.iter().map(|b| format!("{b:02x}")).collect();
            writeln!(f, "{text}")?;
            Ok((key, true))
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let text = std::fs::read_to_string(path)?;
            ObjectId::from_hex(text.trim())
                .map(|id| (*id.as_bytes(), false))
                .map_err(|_| bad("the key file does not hold 64 hexadecimal digits"))
        }
        Err(e) => Err(e),
    }
}

fn answer_to(q: &[u8; 16]) -> Vec<u8> {
    [b"answer".as_slice(), q].concat()
}

fn fill(b: &mut [u8]) -> std::io::Result<()> {
    SystemRandom::new()
        .fill(b)
        .map_err(|_| std::io::Error::other("no random numbers"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_key_file_is_made_once_and_checked() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("key");
        let (a, new) = key_file(&p).unwrap();
        assert!(new && a != [0; 32]);
        assert_eq!(key_file(&p).unwrap(), (a, false));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&p).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        std::fs::write(&p, "short").unwrap();
        assert!(key_file(&p).is_err());
    }

    #[test]
    fn altered_or_replayed_messages_are_refused() {
        let g = Group::start(GroupConfig {
            listen: "127.0.0.1:0".parse().unwrap(),
            peers: vec![],
            key: [3; 32],
            identity: ObjectId::of(b"m"),
        })
        .unwrap();
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let carry = |flip: bool, about: &[u8]| {
            let mut tx = TcpStream::connect(addr).unwrap();
            let (mut rx, _) = l.accept().unwrap();
            g.send(&mut tx, b"question", b"hello".to_vec()).unwrap();
            drop(tx);
            let mut raw = Vec::new();
            rx.read_to_end(&mut raw).unwrap();
            if flip {
                *raw.last_mut().unwrap() ^= 1;
            }
            let mut tx = TcpStream::connect(addr).unwrap();
            let (mut rx, _) = l.accept().unwrap();
            tx.write_all(&raw).unwrap();
            g.receive(&mut rx, about, 100)
        };
        assert_eq!(carry(false, b"question").unwrap(), b"hello");
        assert!(carry(true, b"question").is_err());
        assert!(carry(false, &answer_to(&[1; 16])).is_err());
    }
}
