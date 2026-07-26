#[cfg(feature = "do-stuff")]
use serde::{Deserialize, Serialize};

pub const TESTS_IN_A_BATCH: usize = 16; // 8
pub const INPUTS: usize = 256;
pub const OUTPUTS: usize = 256;
pub const MIXERS: usize = FMA_LAYER1 * INPUTS * 3;
pub const FMA_LAYER1: usize = 256;

pub const TRAINED_PARAMS: usize = MIXERS;
pub const TOTAL_MODEL_PARAMS: usize = TRAINED_PARAMS;
