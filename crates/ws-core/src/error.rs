use crate::id::ObjectId;

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid manifest: {0}")]
    InvalidManifest(String),
    #[error("malformed model file {path}: {reason}")]
    BadModelFile { path: String, reason: String },
    #[error("integrity failure for object {id}: {reason}")]
    Integrity { id: ObjectId, reason: String },
    /// The choice of files fits none that are there.
    #[error("{0}")]
    NothingChosen(String),
    #[error("object {0} is unavailable from every source")]
    Unavailable(ObjectId),
    #[error("signature error: {0}")]
    Signature(String),
    #[error("tensor not found: {0}")]
    TensorNotFound(String),
    #[error("range out of bounds: {0}")]
    OutOfRange(String),
    #[error("deadline exceeded")]
    DeadlineExceeded,
    #[error("operation cancelled")]
    Cancelled,
    #[error("not found: {0}")]
    NotFound(String),
    #[error("reference '{0}' is ambiguous")]
    Ambiguous(String),
    #[error("store error: {0}")]
    Store(String),
}

impl Error {
    /// True when the failure is a full disk or an exhausted quota, which callers can often recover
    /// from (free space, then retry) instead of treating as fatal.
    pub fn is_storage_full(&self) -> bool {
        match self {
            Error::Io(e) => is_storage_full(e),
            _ => false,
        }
    }

    pub fn bad_file(path: impl Into<String>, reason: impl Into<String>) -> Self {
        Error::BadModelFile {
            path: path.into(),
            reason: reason.into(),
        }
    }
}

/// True for `ENOSPC` and quota errors.
pub fn is_storage_full(e: &std::io::Error) -> bool {
    matches!(
        e.kind(),
        std::io::ErrorKind::StorageFull | std::io::ErrorKind::QuotaExceeded
    )
}
