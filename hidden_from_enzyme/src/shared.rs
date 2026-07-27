#[cfg(feature = "do-stuff")]
use serde::{Deserialize, Serialize};

pub const TESTS_IN_A_BATCH: usize = 16;

pub const BITS_IN_INT: usize = 8;
pub const INPUT_INTS: usize = 2;
pub const INPUTS: usize = BITS_IN_INT * INPUT_INTS;
pub const OUTPUT_INTS: usize = 1;
pub const OUTPUTS: usize = BITS_IN_INT * OUTPUT_INTS;

pub const LAYERS: usize = 8;
pub const GATES_PER_LAYER: usize = 64;
/// Not implemented
pub const INPUTS_TO_GATES: usize = 2;
pub const PARAMS_FOR_GATE: usize = 2usize.pow(INPUTS_TO_GATES as u32);

//pub const PARAMS_FOR_MIXER: usize = INPUT_INTS;
//pub const MIXER_PARAMS_PER_LAYER: usize = PARAMS_FOR_MIXER * 2 * 0;

pub const PARAMS_PER_LAYER: usize = PARAMS_FOR_GATE * GATES_PER_LAYER;
pub const MODEL_PARAMS: usize = PARAMS_PER_LAYER * LAYERS;
