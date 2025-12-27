#![deny(unsafe_op_in_unsafe_fn)]
#![doc = include_str!("../README.md")]

mod collector;
mod crystalline_box;
mod header;
mod membarrier;
mod raw;
mod tls;
mod utils;

pub mod reclaim;

pub use collector::{Atomic, Collector, Guard, LocalHandle};
pub use crystalline_box::CrystallineBox;
