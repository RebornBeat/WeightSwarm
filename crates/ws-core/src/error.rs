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
    pub fn bad_file(path: impl Into<String>, reason: impl Into<String>) -> Self {
        Error::BadModelFile { path: path.into(), reason: reason.into() }
    }
}
