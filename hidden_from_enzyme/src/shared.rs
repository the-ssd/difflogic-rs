#[cfg(feature = "do-stuff")]
use serde::{Deserialize, Serialize};

pub const CONTEXT_WINDOW: usize = 32;
pub const FEATURES_PER_TOKEN: usize = 32;
pub const VOCAB_SIZE: usize = 28996;
pub const TESTS_IN_A_BATCH: usize = 32; // 8
pub const INPUTS: usize = FEATURES_PER_TOKEN * CONTEXT_WINDOW;
pub const TOTAL_MODEL_PARAMS: usize =
    FEATURES_PER_TOKEN * VOCAB_SIZE + FEATURES_PER_TOKEN * CONTEXT_WINDOW * 256;
pub const INPUTTED_MODEL_PARAMS: usize =
    FEATURES_PER_TOKEN * CONTEXT_WINDOW + FEATURES_PER_TOKEN * CONTEXT_WINDOW * 256;

#[derive(Clone)]
pub struct ModelConsts {
    pub correct_byte: usize,
}

impl ModelConsts {
    pub fn new() -> Self {
        ModelConsts { correct_byte: 0 }
    }
}
