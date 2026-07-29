#![allow(unused)]
#[cfg(feature = "do-stuff")]
mod implementation;
pub mod shared;
pub use shared::*;

#[unsafe(no_mangle)]
pub fn run(normal: Func, derivative: DFunc) {
    #[cfg(feature = "do-stuff")]
    implementation::run(normal, derivative)
}
