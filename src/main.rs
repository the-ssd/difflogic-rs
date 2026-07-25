#![allow(unused)]

//mod model;
//use model::*;

use std::{error::Error, time::Instant};

use echidna::{Reverse, Scalar};
use num_traits::Float;
use rand::{RngExt, seq::IndexedRandom};
use tokenizers::Tokenizer;

pub const CONTEXT_WINDOW: usize = 32;
pub const FEATURES_PER_TOKEN: usize = 32;
pub const VOCAB_SIZE: usize = 28996;
pub const TESTS_IN_A_BATCH: usize = 32; // 8
pub const MODEL_PARAMS: usize =
    FEATURES_PER_TOKEN * VOCAB_SIZE + FEATURES_PER_TOKEN * CONTEXT_WINDOW * 256;

fn main() {
    fn load_parameters() -> Result<Vec<f32>, Box<dyn Error>> {
        let params: Vec<f32> = postcard::from_bytes(&std::fs::read("parameters.bin")?)?;
        if params.len() != MODEL_PARAMS {
            return Err(Box::new(std::io::Error::other("different len")));
        }

        Ok(params)
    }

    let mut parameters = load_parameters().unwrap_or_else(|_| {
        println!("Parameters updated, making new once");
        let mut v = vec![0.0; MODEL_PARAMS];
        v.fill_with(rand::random);
        v
    });

    let mut rng = &mut rand::rng();
    let tokenizer = Tokenizer::from_bytes(include_bytes!("../tokenizer.json")).unwrap();
    let sources: Vec<String> =
        postcard::from_bytes(&std::fs::read("sources.bin").unwrap()).unwrap();

    let mut running_average = 0.0;
    println!("Starting...");

    let mut velocity = vec![0.0; MODEL_PARAMS];
    let mut variance = vec![0.0; MODEL_PARAMS];

    let beta1: f32 = 0.9;
    let beta2: f32 = 0.999;
    let alpha = 0.001; // 0.01
    let epsilon = 1e-8; // 1e-7
    //let epsilon = f64::EPSILON; // 1e-7

    let mut step = 1;
    loop {
        let start_time = Instant::now();

        let derivatives = echidna::grad(
            |parameters| {
                let (token_embeddings, parameters) =
                    parameters.split_at(FEATURES_PER_TOKEN * VOCAB_SIZE);
                let (token_embeddings, _) = token_embeddings.as_chunks::<FEATURES_PER_TOKEN>();

                let mut cost: Reverse<f32> = 0.0.into();
                for _ in 0..TESTS_IN_A_BATCH {
                    let src = sources.choose(rng).unwrap();
                    let start = rng.random_range(0..src.len());
                    let end = rng.random_range(start..src.len());
                    let new_src: String = src.chars().skip(start).take(end - start).collect();

                    let encoding = tokenizer.encode(new_src, false).unwrap();
                    let ids = encoding.get_ids();
                    let next_byte =
                        (src.chars().nth(end + 1).unwrap_or(char::MIN) as u32).min(255) as usize;

                    let mut inputs = [0.0.into(); FEATURES_PER_TOKEN * CONTEXT_WINDOW];

                    for i in 0..CONTEXT_WINDOW {
                        let index = ids.len() as i32 - i as i32 - 1;
                        if index < 0 {
                            break;
                        }

                        let id = ids[index as usize];
                        let token = token_embeddings[id as usize];
                        let end_index =
                            CONTEXT_WINDOW * FEATURES_PER_TOKEN - i * FEATURES_PER_TOKEN;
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

                    let mut model_output = [0.0.into(); 256];
                    model_output[0] = parameters[0];

                    for i in 0..256 {
                        for j in 0..FEATURES_PER_TOKEN * CONTEXT_WINDOW {
                            model_output[i] = model_output[i]
                                + inputs[j]
                                    * parameters[(i * FEATURES_PER_TOKEN * CONTEXT_WINDOW) + j];
                        }
                    }

                    let predictions = softmax(model_output);

                    cost = cost - predictions[next_byte].ln();
                }

                cost / TESTS_IN_A_BATCH as f32
            },
            &parameters,
        );

        let val: f64 = 0.0;
        // differentiable_block.derivative(params);

        let run_dur = start_time.elapsed();

        //dbg!(&derivatives);

        if running_average == 0.0 {
            running_average = val;
        }
        running_average = running_average * 0.95 + val * 0.05;

        println!("\n");
        println!("Current cost: {val}");
        println!("Average cost: {running_average}");
        println!(
            "Current parameters: {:?}...",
            &parameters[FEATURES_PER_TOKEN * VOCAB_SIZE + 1..][0..8]
        );
        println!(
            "Current derivatives: {:?}...",
            &derivatives[FEATURES_PER_TOKEN * VOCAB_SIZE + 1..][0..8]
        );
        println!("Time to run: {run_dur:?}");

        for i in 0..parameters.len() {
            // HACK: Fix for lookup table
            if derivatives[i] == 0.0 {
                continue;
            }

            velocity[i] = velocity[i] * beta1 + derivatives[i] * (1.0 - beta1);
            variance[i] = variance[i] * beta2 + derivatives[i] * derivatives[i] * (1.0 - beta2);

            let velocity = velocity[i] / (1.0 - beta1.powi(step) + epsilon);
            let variance = variance[i] / (1.0 - beta2.powi(step) + epsilon);

            parameters[i] = parameters[i] - (velocity / (variance.sqrt() + epsilon)) * alpha;
        }

        step += 1;
        loop {}
        /*
        std::fs::write(
            "parameters.bin",
            postcard::to_allocvec(&model_params).unwrap(),
        )
        .unwrap();*/
    }
}

fn softmax<const N: usize, T: Scalar>(input: [T; N]) -> [T; N] {
    let max = *input
        .iter()
        .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap();

    let predictions = input.map(|x| (x - max).exp());
    let sum = predictions.iter().copied().reduce(|a, b| a + b).unwrap();
    predictions.map(|x| x / sum)
}
