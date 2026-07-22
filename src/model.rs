use std::marker::PhantomData;

use ad_trait::{AD, differentiable_function::DifferentiableFunctionTrait, reverse_ad::adr::adr};
use rand::{RngExt, seq::IndexedRandom};
use tokenizers::Tokenizer;

// in UTF-8 characters
pub const CONTEXT_WINDOW: usize = 32;
pub const FEATURES_PER_TOKEN: usize = 32;
pub const VOCAB_SIZE: usize = 28996;
pub const TESTS_IN_A_BATCH: usize = 32; // 8

#[derive(Clone)]
pub struct Model<T: AD> {
    tokenizer: Tokenizer,
    sources: Vec<String>,
    __phantom: PhantomData<T>,
}

pub fn new() -> Model<f64> {
    //let tokenizer = Tokenizer::from_pretrained("bert-base-cased", None).unwrap();
    let tokenizer = Tokenizer::from_bytes(include_bytes!("../tokenizer.json")).unwrap();
    let sources = postcard::from_bytes(&std::fs::read("sources.bin").unwrap()).unwrap();

    Model {
        tokenizer,
        sources,
        __phantom: PhantomData::default(),
    }
}

impl<T: AD> DifferentiableFunctionTrait<T> for Model<T> {
    const NAME: &'static str = "Model";

    fn num_outputs(&self) -> usize {
        1
    }

    fn num_inputs(&self) -> usize {
        // NOTE: Must switch to active params only, because using all effects velocity of Adam
        // HACK:ed Skipping where derivatives are 0

        // self.tokenizer.get_vocab_size(false)
        FEATURES_PER_TOKEN * VOCAB_SIZE + FEATURES_PER_TOKEN * CONTEXT_WINDOW * 256
        //100_000_000
        //FEATURES_PER_TOKEN * CONTEXT_WINDOW
    }

    fn call(&self, parameters: &[T], freeze: bool) -> Vec<T> {
        if freeze {
            panic!();
        }

        let (token_embeddings, parameters) = parameters.split_at(FEATURES_PER_TOKEN * VOCAB_SIZE);
        let (token_embeddings, _) = token_embeddings.as_chunks::<FEATURES_PER_TOKEN>();

        let mut rng = &mut rand::rng();

        let mut cost = T::from(0.0);
        for _ in 0..TESTS_IN_A_BATCH {
            let src = self.sources.choose(rng).unwrap();
            let start = rng.random_range(0..src.len());
            let end = rng.random_range(start..src.len());
            let new_src: String = src.chars().skip(start).take(end - start).collect();

            let encoding = self.tokenizer.encode(new_src, false).unwrap();
            let ids = encoding.get_ids();

            let mut inputs = [T::from(0.0); FEATURES_PER_TOKEN * CONTEXT_WINDOW];

            for i in 0..CONTEXT_WINDOW {
                let index = ids.len() as i32 - i as i32 - 1;
                if index < 0 {
                    break;
                }

                let id = ids[index as usize];
                let token = token_embeddings[id as usize];
                let end_index = CONTEXT_WINDOW * FEATURES_PER_TOKEN - i * FEATURES_PER_TOKEN;
                let start_index = end_index - FEATURES_PER_TOKEN;
                inputs[start_index..end_index].copy_from_slice(&token);
            }

            // Parameter allocations: Each char to 32 bit (each bit is a float) to be used in a hashmap
            // Inputs = FEATURES_PER_TOKEN * CONTEXT_WINDOW = 1024
            // One slice has 1024 instructions of each kind. FMA, Div, CMP (Float Land) <=To/From=> (Int Land) And, Or, Xor, Shift, CMP (==, Max value/index, < and >)
            // 128 slices ... fuuuu
            // FMA 3 inputs all linked to previous layer. 3 * 1024 * 1024 = 3.1 mil
            // Output = 256 each one per each byte of UTF-8 after softmax

            let next_byte =
                (src.chars().nth(end + 1).unwrap_or(char::MIN) as u32).min(255) as usize;

            let mut model_output = [T::from(0.0); 256];
            for i in 0..256 {
                for j in 0..FEATURES_PER_TOKEN * CONTEXT_WINDOW {
                    model_output[i] = model_output[i]
                        + inputs[j] * parameters[(i * FEATURES_PER_TOKEN * CONTEXT_WINDOW) + j];
                }
            }

            let predictions = Self::softmax(model_output);

            cost = cost - predictions[next_byte].ln();
        }
        let cost = cost / T::from(TESTS_IN_A_BATCH as f32);

        vec![cost]
    }
}

impl<T: AD> Model<T> {
    fn softmax<const N: usize>(input: [T; N]) -> [T; N] {
        let max = *input
            .iter()
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();

        let predictions = input.map(|x| (x - max).exp());
        let sum = predictions.iter().copied().reduce(|a, b| a + b).unwrap();
        predictions.map(|x| x / sum)
    }

    fn sigmoid(input: T) -> T {
        T::from(1.0) / (T::from(1.0) + (-input).exp())
    }

    /*fn sigmoid_like(input: T) -> T {
        T::from(1.0) / (T::from(1.0) + (input).abs())
    }*/

    fn greater(a: T, b: T) -> T {
        let temperature: T = T::from(4.0);
        Self::sigmoid(temperature * (a - b))
    }

    fn equal(a: T, b: T) -> T {
        let tolerance = T::from(1.0);
        (-(a - b).powi(2) / (T::from(2.0) * tolerance.powi(2))).exp()
    }

    pub fn to_adfn(&self) -> Model<adr> {
        // Model<adfn<4096>>
        Model {
            tokenizer: self.tokenizer.clone(),
            sources: self.sources.clone(),
            __phantom: PhantomData::default(),
        }
    }
}
