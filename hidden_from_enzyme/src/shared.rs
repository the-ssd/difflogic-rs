#[cfg(feature = "do-stuff")]
use serde::{Deserialize, Serialize};

pub const TESTS_IN_A_BATCH: usize = 32; // 8
pub const INPUTS: usize = 1024;
pub const OUTPUTS: usize = 256;
pub const TRAINED_PARAMS: usize = 1024 * 256;

pub const TOTAL_MODEL_PARAMS: usize = TRAINED_PARAMS;
