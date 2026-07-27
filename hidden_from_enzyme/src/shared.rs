#[cfg(feature = "do-stuff")]
use serde::{Deserialize, Serialize};

pub const TESTS_IN_A_BATCH: usize = 16;

pub const BITS_IN_INT: usize = 32;
pub const INPUT_INTS: usize = 8;
pub const INPUTS: usize = BITS_IN_INT * INPUT_INTS;
pub const OUTPUT_INTS: usize = 1;
pub const OUTPUTS: usize = BITS_IN_INT * OUTPUT_INTS;

pub const PARAMS_FOR_MIXER: usize = INPUT_INTS + 1 + BITS_IN_INT;
pub const LAYERS: usize = 16;
pub const MIXER_PARAMS_PER_LAYER: usize =
    PARAMS_FOR_MIXER * 2 * (AND_PER_LAYER + OR_PER_LAYER + XOR_PER_LAYER + PLUS_PER_LAYER);

pub const OPERATIONS_PER_LAYER: usize =
    AND_PER_LAYER + OR_PER_LAYER + XOR_PER_LAYER + PLUS_PER_LAYER;
pub const AND_PER_LAYER: usize = 2;
pub const OR_PER_LAYER: usize = 2;
pub const XOR_PER_LAYER: usize = 2;
pub const PLUS_PER_LAYER: usize = 2;

pub const TRAINED_PARAMS: usize = MIXER_PARAMS_PER_LAYER * LAYERS;
pub const TOTAL_MODEL_PARAMS: usize = TRAINED_PARAMS;
