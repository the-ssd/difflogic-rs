#[cfg(feature = "do-stuff")]
use serde::{Deserialize, Serialize};

pub const CONTEXT_WINDOW: usize = 32;
pub const FEATURES_PER_TOKEN: usize = 32;
pub const VOCAB_SIZE: usize = 28996;
pub const TESTS_IN_A_BATCH: usize = 32; // 8

#[derive(Debug, Clone)]
#[cfg_attr(feature = "do-stuff", derive(Serialize, Deserialize))]
pub struct ModelTracked {
    //pub token_embeddings: Vec<[f32; FEATURES_PER_TOKEN]>,
    pub inputs: Vec<f32>,
    pub test: Vec<f32>,
}

impl ModelTracked {
    pub fn new() -> Self {
        ModelTracked {
            //token_embeddings: vec![[0.0; _]; VOCAB_SIZE],
            inputs: vec![0.0; CONTEXT_WINDOW * FEATURES_PER_TOKEN],
            test: (0..1190016).map(|_| 0.0).collect(),
        }
    }

    #[cfg(feature = "do-stuff")]
    pub fn randomize(&mut self) {
        /*for i in &mut self.token_embeddings {
            i.fill_with(rand::random);
        }*/

        self.test.fill_with(rand::random);
    }
}

#[derive(Clone)]
pub struct ModelConsts {
    pub correct_byte: usize,
}
impl ModelConsts {
    pub fn new() -> Self {
        ModelConsts { correct_byte: 0 }
    }
}
