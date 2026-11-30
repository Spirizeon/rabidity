//! rabidity: weaponise HF models for offensive security (Rust port).

pub mod cli;
pub mod corpus;
pub mod data;
pub mod devices;
pub mod error;
pub mod evaluate;
pub mod heretic;
pub mod ml;
pub mod port;
pub mod train;

pub use error::{RabidityError, Result};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
