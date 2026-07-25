use rand::{RngExt, seq::IndexedRandom};
use tokenizers::Tokenizer;

use crate::shared::*;
use std::{error::Error, time::Instant};

pub fn run(derivative: crate::DFunc) {
    fn load_parameters(len: usize) -> Result<ModelTracked, Box<dyn Error>> {
        let params: ModelTracked = postcard::from_bytes(&std::fs::read("parameters.bin")?)?;
        /*if params.len() != len {
            return Err(Box::new(std::io::Error::other("different len")));
        }*/

        Ok(params)
    }
    let size = 1190016;

    let mut model_params = load_parameters(size).unwrap_or_else(|_| {
        println!("Parameters updated, making new once");
        let mut params = ModelTracked::new();
        params.randomize();
        params
    });
    // TODO: Load them
    let mut token_embeddings: Vec<[f32; FEATURES_PER_TOKEN]> = vec![[0.0; _]; VOCAB_SIZE];

    let mut model_derivatives = ModelTracked::new();
    let mut model_consts = ModelConsts::new();

    let mut rng = &mut rand::rng();
    let tokenizer = Tokenizer::from_bytes(include_bytes!("../../../tokenizer.json")).unwrap();
    let sources: Vec<String> =
        postcard::from_bytes(&std::fs::read("sources.bin").unwrap()).unwrap();
    let mut running_average = 0.0;
    println!("Starting...");

    let mut velocity = vec![0.0; model_params.test.len()];
    let mut variance = vec![0.0; model_params.test.len()];

    let beta1: f32 = 0.9;
    let beta2: f32 = 0.999;
    let alpha = 0.001; // 0.01
    let epsilon = 1e-8; // 1e-7
    //let epsilon = f64::EPSILON; // 1e-7

    let mut step = 1;
    loop {
        let start_time = Instant::now();
        let src = sources.choose(rng).unwrap();
        let start = rng.random_range(0..src.len());
        let end = rng.random_range(start..src.len());
        let new_src: String = src.chars().skip(start).take(end - start).collect();

        let encoding = tokenizer.encode(new_src, false).unwrap();
        let ids = encoding.get_ids();
        let next_byte = (src.chars().nth(end + 1).unwrap_or(char::MIN) as u32).min(255) as usize;
        model_consts.correct_byte = next_byte;

        let mut inputs = [0.0f32; FEATURES_PER_TOKEN * CONTEXT_WINDOW];

        for i in 0..CONTEXT_WINDOW {
            let index = ids.len() as i32 - i as i32 - 1;
            if index < 0 {
                break;
            }

            let id = ids[index as usize];
            let token = &token_embeddings[id as usize];

            let end_index = CONTEXT_WINDOW * FEATURES_PER_TOKEN - i * FEATURES_PER_TOKEN;
            let start_index = end_index - FEATURES_PER_TOKEN;
            inputs[start_index..end_index].copy_from_slice(token);
        }

        let val = derivative(&model_params, &mut model_derivatives, model_consts);
        // differentiable_block.derivative(params);

        let run_dur = start_time.elapsed();

        let derivatives: Vec<f32> = model_derivatives.test.as_slice().to_vec();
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
            &model_params.test[FEATURES_PER_TOKEN * VOCAB_SIZE + 1..][0..8]
        );
        println!(
            "Current derivatives: {:?}...",
            &derivatives[FEATURES_PER_TOKEN * VOCAB_SIZE + 1..][0..8]
        );
        println!("Time to run: {run_dur:?}");

        for i in 0..model_params.test.len() {
            // HACK: Fix for lookup table
            if derivatives[i] == 0.0 {
                continue;
            }

            velocity[i] = velocity[i] * beta1 + derivatives[i] * (1.0 - beta1);
            variance[i] = variance[i] * beta2 + derivatives[i] * derivatives[i] * (1.0 - beta2);

            let velocity = velocity[i] / (1.0 - beta1.powi(step) + epsilon);
            let variance = variance[i] / (1.0 - beta2.powi(step) + epsilon);

            model_params.test[i] =
                model_params.test[i] - (velocity / (variance.sqrt() + epsilon)) * alpha;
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

/*
    let mut sources: Vec<String> = vec![];

    for path in include_str!("../rust_code_paths").split('\n') {
        let Ok(src) = std::fs::read_to_string(path) else {
            continue;
        };
        if src.len() == 0 {
            continue;
        }

        sources.push(src);
    }
    let ser = postcard::to_allocvec(&sources).unwrap();
    std::fs::write("sources.bin", ser);

    return;
*/
