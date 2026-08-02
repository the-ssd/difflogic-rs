#![allow(unused)]
#![allow(special_module_name)]
#![feature(portable_simd)]
#[cfg(feature = "do-stuff")]
mod implementation;
#[cfg(feature = "do-stuff")]
mod main;
pub mod shared;
pub use shared::*;

#[unsafe(no_mangle)]
pub fn run(normal: Func, derivative: DFunc) {
    #[cfg(feature = "do-stuff")]
    implementation::Runner::run(normal, derivative)
}
