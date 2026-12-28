use rand::{distr::weighted::WeightedIndex, rngs::SmallRng};

pub type DFunc = fn(
    &[IOType],
    &[FPType],
    &mut [FPType],
    &mut [Vec<FPType>; 4],
    &(Vec<FPType>, WeightedIndex<f32>),
) -> FPType;
pub type Func = fn(
    &[IOType],
    &[FPType],
    &mut [FPType],
    &mut [FPType],
    &(Vec<FPType>, WeightedIndex<f32>),
) -> FPType;
pub type IOType = u32;
pub type FPType = f32;

pub const TESTS_IN_A_BATCH: usize = 8;
pub const ADAM_ALPHA: FPType = 0.01; // 0.001

pub const INPUTS: usize = CONTEXT_LENGTH; // 28 * 28 * 2; // CIFAR-10 1024 * 3; CONTEXT_LENGTH
pub const OUTPUTS: usize = CONTEXT_LENGTH; //CONTEXT_LENGTH; // 1; //TEST_CASES;
pub const TMP_SIZE: usize = VOCAB_SIZE;

pub const LAYERS: usize = 1;
pub const GATES_PER_LAYER: usize = 2usize.pow(10);
pub const CONNECTION_OPTIONS: usize = 1; // 95 when 2; ~88 when 1
pub const INPUTS_TO_GATES: usize = 2;
pub const PARAMS_FOR_GATE: usize = 2usize.pow(INPUTS_TO_GATES as u32);

pub const EMBEDDING_DIMENSION: usize = 64; // SmolLM-135M uses 576 
pub const HIDDEN_DIMENSION: usize = 512; // SmolLM-135M uses 1536
pub const CONTEXT_LENGTH: usize = 128;
pub const VOCAB_SIZE: usize = 32768;
// 9:3 Q:KV
// SmolLM-135M 30 transformer blocks
pub const PARAMS_FOR_EMBEDDING_TABLE: usize = EMBEDDING_DIMENSION * VOCAB_SIZE;
pub const TEST_CASES: usize = 64;
pub const INITIAL_TEMPERATURE: FPType = 1.0;

pub const PARAMS_PER_LAYER: usize =
    (PARAMS_FOR_GATE + CONNECTION_OPTIONS * INPUTS_TO_GATES) * GATES_PER_LAYER;
pub const MODEL_PARAMS_PER_LAYER_NO_TRICKS: usize = PARAMS_FOR_GATE * GATES_PER_LAYER * LAYERS;

pub const MODEL_PARAMS_WITHOUT_EMDEBBING: usize = PARAMS_PER_LAYER * LAYERS + 1; // + 1 for temperature
pub const MODEL_PARAMS: usize = MODEL_PARAMS_WITHOUT_EMDEBBING + PARAMS_FOR_EMBEDDING_TABLE; // * 2;

///////////////////////////////////////////////////////
////                                               ////
///////////////////////////////////////////////////////
