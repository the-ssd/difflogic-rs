#![allow(unused)]
#![allow(special_module_name)]
#![feature(f16)]
#![feature(f32_from_f16)]

#[cfg(feature = "do-stuff")]
mod implementation;
// rust analyzer fix
#[cfg(feature = "do-stuff")]
mod main;
pub mod shared;
pub use shared::*;

#[unsafe(no_mangle)]
pub fn run(normal: Func, derivative: DFunc) {
    #[cfg(feature = "do-stuff")]
    implementation::Runner::run(normal, derivative)
}
