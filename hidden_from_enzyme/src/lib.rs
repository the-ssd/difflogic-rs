#[cfg(feature = "do-stuff")]
mod implementation;
mod inputs;
pub use inputs::*;

type DFunc = fn(&ModelTracked, &mut ModelTracked, ModelConsts) -> f32;

#[unsafe(no_mangle)]
pub fn run(derivative: DFunc) {
    #[cfg(feature = "do-stuff")]
    implementation::run(derivative)
}
