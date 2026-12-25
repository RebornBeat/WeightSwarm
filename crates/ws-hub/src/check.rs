//! Comparing what arrives with the hashes the place publishes.

use std::collections::BTreeMap;

use sha1::Digest;
use ws_core::builder::ChunkSink;
use ws_core::{Error, ObjectId, Result};

use crate::RemoteFile;

type Told<'a, T> = Option<Box<dyn FnMut(T) + 'a>>;

/// Computes the hashes places publish while the chunks of an import pass through to `inner`. A file that does not match stops the
/// import, before anything about it is recorded.
pub struct Checked<'a> {
    inner: &'a mut dyn ChunkSink,
    expect: BTreeMap<String, RemoteFile>,
    now: Option<(sha2::Sha256, sha1::Sha1)>,
    /// SHA-256 of every file read.
    pub sha256: BTreeMap<String, String>,
    /// Git's hash of every file read.
    pub git: BTreeMap<String, String>,
    /// Files the place publishes no hash for.
    pub unchecked: Vec<String>,
    progress: Told<'a, u64>,
    #[allow(clippy::type_complexity)]
    done: Option<Box<dyn FnMut(&str) + 'a>>,
}

impl<'a> Checked<'a> {
    pub fn new(inner: &'a mut dyn ChunkSink, files: &[RemoteFile]) -> Self {
        Checked {
            inner,
            expect: files.iter().map(|f| (f.path.clone(), f.clone())).collect(),
            now: None,
            sha256: BTreeMap::new(),
            git: BTreeMap::new(),
            unchecked: Vec::new(),
            progress: None,
            done: None,
        }
    }

    /// Is told of every so many bytes read.
    pub fn on_progress(mut self, f: impl FnMut(u64) + 'a) -> Self {
        self.progress = Some(Box::new(f));
        self
    }

    /// Is told of every file that was read and matched.
    pub fn on_file(mut self, f: impl FnMut(&str) + 'a) -> Self {
        self.done = Some(Box::new(f));
        self
    }
}

impl ChunkSink for Checked<'_> {
    fn begin_file(&mut self, path: &str, size: u64) -> Result<()> {
        if let Some(want) = self.expect.get(path).and_then(|f| f.size)
            && want != size
        {
            return Err(Error::bad_file(
                path,
                format!("it is {size} bytes, the listing says {want}"),
            ));
        }
        let mut git = sha1::Sha1::new();
        git.update(format!("blob {size}\0"));
        self.now = Some((sha2::Sha256::new(), git));
        self.inner.begin_file(path, size)
    }

    fn put(&mut self, id: &ObjectId, data: &[u8]) -> Result<()> {
        if let Some((a, b)) = &mut self.now {
            a.update(data);
            b.update(data);
        }
        self.inner.put(id, data)?;
        if let Some(p) = &mut self.progress {
            p(data.len() as u64);
        }
        Ok(())
    }

    fn end_file(&mut self, path: &str) -> Result<()> {
        let (a, b) = self.now.take().expect("a file was begun");
        let (sha, git) = (hex::encode(a.finalize()), hex::encode(b.finalize()));
        let want = self.expect.get(path);
        let wrong = |what: &str, got: &str, want: &str| {
            Err(Error::bad_file(
                path,
                format!(
                    "its {what} is {got}, but the place it came from says {want}: nothing was kept as a model"
                ),
            ))
        };
        let sha_there = want.and_then(|f| f.sha256.as_ref());
        let git_there = want.and_then(|f| f.git_sha1.as_ref());
        if let Some(w) = sha_there.filter(|w| !w.eq_ignore_ascii_case(&sha)) {
            return wrong("SHA-256", &sha, w);
        }
        if let Some(w) = git_there.filter(|w| !w.eq_ignore_ascii_case(&git)) {
            return wrong("git hash", &git, w);
        }
        if sha_there.is_none() && git_there.is_none() {
            self.unchecked.push(path.to_string());
        }
        self.sha256.insert(path.to_string(), sha);
        self.git.insert(path.to_string(), git);
        self.inner.end_file(path)?;
        if let Some(d) = &mut self.done {
            d(path);
        }
        Ok(())
    }
}
