#![allow(unused)]
#[cfg(feature = "do-stuff")]
mod implementation;
pub mod shared;
use shared::*;

pub type DFunc = fn(&Vec<f32>, &mut Vec<f32>, ModelConsts) -> f32;

#[unsafe(no_mangle)]
pub fn run(derivative: DFunc) {
    #[cfg(feature = "do-stuff")]
    implementation::run(derivative)
}
