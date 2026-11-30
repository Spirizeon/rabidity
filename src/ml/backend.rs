//! Tensor backend selection.
//!
//! The CPU/CUDA build uses the published `candle-core` crate.  The `rocm`
//! feature swaps in Candle's HIP fork, which provides `Device::new_rocm` and
//! the same tensor API.  Keeping the re-export here means every ML module is
//! written once and compiled against either backend.

#[cfg(feature = "rocm")]
pub use candle_core_rocm::*;

#[cfg(not(feature = "rocm"))]
pub use candle_core::*;
