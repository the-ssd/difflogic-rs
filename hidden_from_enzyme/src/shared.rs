pub type DFunc = fn(&Vec<f32>, &Vec<f32>, &mut Vec<f32>) -> (f32, Vec<f32>);
pub type Func = fn(&Vec<f32>, &Vec<f32>) -> (f32, Vec<f32>);
pub const TESTS_IN_A_BATCH: usize = 16;

pub const INPUTS: usize = 28 * 28 * 2; // CIFAR-10 1024 * 3
pub const OUTPUTS: usize = 1;

pub const LAYERS: usize = 8;
pub const GATES_PER_LAYER: usize = 2usize.pow(13);
pub const CONNECTION_OPTIONS: usize = 1;
pub const INPUTS_TO_GATES: usize = 2;
pub const PARAMS_FOR_GATE: usize = 2usize.pow(INPUTS_TO_GATES as u32);

//pub const PARAMS_FOR_MIXER: usize = INPUT_INTS;
//pub const MIXER_PARAMS_PER_LAYER: usize = PARAMS_FOR_MIXER * 2 * 0;
//pub const GATES_TO_OUTPUTS_PARAMS: usize = 10 * GATES_PER_LAYER;
pub const PARAMS_PER_LAYER: usize =
    (PARAMS_FOR_GATE + CONNECTION_OPTIONS * INPUTS_TO_GATES) * GATES_PER_LAYER;
pub const MODEL_PARAMS_PER_LAYER_NO_TRICKS: usize = PARAMS_FOR_GATE * GATES_PER_LAYER * LAYERS;
pub const MODEL_PARAMS: usize = PARAMS_PER_LAYER * LAYERS;

///////////////////////////////////////////////////////
////                                               ////
///////////////////////////////////////////////////////
