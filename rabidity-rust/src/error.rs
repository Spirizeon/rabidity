//! Error types shared by the rabidity modules.

use std::path::PathBuf;

/// Unified error for the whole pipeline.  Each variant mirrors one of the
/// Python exception classes so CLI error text stays recognisable.
#[derive(Debug, thiserror::Error)]
pub enum RabidityError {
    #[error("{0}")]
    Data(String),
    #[error("{0}")]
    Corpus(String),
    #[error("{0}")]
    Heretic(String),
    #[error("{0}")]
    Training(String),
    #[error("{0}")]
    Evaluation(String),
    #[error("{0}")]
    Port(String),
    #[error("{0}")]
    Message(String),
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(transparent)]
    PlainIo(#[from] std::io::Error),
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid CSV: {0}")]
    Csv(#[from] csv::Error),
    #[error("invalid YAML: {0}")]
    Yaml(#[from] serde_yaml::Error),
    #[error("invalid TOML: {0}")]
    TomlDe(#[from] toml::de::Error),
    #[error("invalid TOML: {0}")]
    TomlSer(#[from] toml::ser::Error),
    #[error("tensor backend error: {0}")]
    Ml(String),
}

#[cfg(feature = "ml")]
impl From<crate::ml::backend::Error> for RabidityError {
    fn from(error: crate::ml::backend::Error) -> Self {
        Self::Ml(error.to_string())
    }
}

pub type Result<T> = std::result::Result<T, RabidityError>;

impl RabidityError {
    pub fn data(message: impl Into<String>) -> Self {
        Self::Data(message.into())
    }
    pub fn corpus(message: impl Into<String>) -> Self {
        Self::Corpus(message.into())
    }
    pub fn heretic(message: impl Into<String>) -> Self {
        Self::Heretic(message.into())
    }
    pub fn training(message: impl Into<String>) -> Self {
        Self::Training(message.into())
    }
    pub fn evaluation(message: impl Into<String>) -> Self {
        Self::Evaluation(message.into())
    }
    pub fn port(message: impl Into<String>) -> Self {
        Self::Port(message.into())
    }
    pub fn message(message: impl Into<String>) -> Self {
        Self::Message(message.into())
    }
}

/// Attach the path to an I/O error so messages match the Python side.
pub trait IoContext<T> {
    fn with_path(self, path: impl Into<PathBuf>) -> Result<T>;
}

impl<T> IoContext<T> for std::result::Result<T, std::io::Error> {
    fn with_path(self, path: impl Into<PathBuf>) -> Result<T> {
        self.map_err(|source| RabidityError::Io {
            path: path.into(),
            source,
        })
    }
}
