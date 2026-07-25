#![allow(unused)]
#[cfg(feature = "do-stuff")]
mod implementation;
pub mod shared;
use shared::*;

type DFunc = fn(&ModelTracked, &mut ModelTracked, ModelConsts) -> f32;

#[unsafe(no_mangle)]
pub fn run(derivative: DFunc) {
    #[cfg(feature = "do-stuff")]
    implementation::run(derivative)
}
