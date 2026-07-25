use rand::{RngExt, seq::IndexedRandom};
use tokenizers::Tokenizer;

use crate::shared::*;
use std::{error::Error, time::Instant};

pub fn run(derivative: crate::DFunc) {
    fn load_parameters() -> Result<Vec<f32>, Box<dyn Error>> {
        let params: Vec<f32> = postcard::from_bytes(&std::fs::read("parameters.bin")?)?;
        if params.len() != TOTAL_MODEL_PARAMS {
            return Err(Box::new(std::io::Error::other("different len")));
        }

        Ok(params)
    }

    let mut parameters = load_parameters().unwrap_or_else(|_| {
        println!("Parameters updated, making new once");
        let mut params = vec![0.0; TOTAL_MODEL_PARAMS];
        params.fill_with(rand::random);
        params
    });

    /*let mut token_embeddings: Vec<[f32; FEATURES_PER_TOKEN]> = vec![[0.0; _]; VOCAB_SIZE];
    token_embeddings.fill_with(rand::random);*/

    let mut model_consts = ModelConsts::new();

    let mut rng = &mut rand::rng();
    let tokenizer = Tokenizer::from_bytes(include_bytes!("../../../tokenizer.json")).unwrap();
    let sources: Vec<String> =
        postcard::from_bytes(&std::fs::read("sources.bin").unwrap()).unwrap();
    let mut running_average = 0.0;
    println!("Starting...");

    let mut velocity = vec![0.0; TOTAL_MODEL_PARAMS];
    let mut variance = vec![0.0; TOTAL_MODEL_PARAMS];

    let beta1: f32 = 0.9;
    let beta2: f32 = 0.999;
    let alpha = 0.0001; // 0.01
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

        let (token_embeddings, model_parameters) =
            parameters.split_at_mut(FEATURES_PER_TOKEN * VOCAB_SIZE);
        let (token_embeddings, _) = token_embeddings.as_chunks_mut::<FEATURES_PER_TOKEN>();
        let mut model_inputs = vec![0.0; INPUTTED_MODEL_PARAMS];
        model_inputs[INPUTS..].copy_from_slice(model_parameters);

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
        model_inputs[0..INPUTS].copy_from_slice(&inputs);

        let mut model_derivatives = vec![0.0; model_inputs.len()];

        let val = derivative(&model_inputs, &mut model_derivatives, model_consts.clone());
        if !model_derivatives[0].is_finite() {
            panic!("Error");
        }
        let (model_inputs, model_derivatives) = model_derivatives.split_at(INPUTS);

        let mut derivatives = vec![0.0; TOTAL_MODEL_PARAMS];
        derivatives[FEATURES_PER_TOKEN * VOCAB_SIZE..].copy_from_slice(&model_derivatives);

        for i in 0..CONTEXT_WINDOW {
            let index = ids.len() as i32 - i as i32 - 1;
            if index < 0 {
                break;
            }

            let end_index = CONTEXT_WINDOW * FEATURES_PER_TOKEN - i * FEATURES_PER_TOKEN;
            let start_index = end_index - FEATURES_PER_TOKEN;

            let id = ids[index as usize];
            token_embeddings[id as usize].copy_from_slice(&model_inputs[start_index..end_index]);
        }

        // differentiable_block.derivative(params);

        let run_dur = start_time.elapsed();

        //let derivatives: Vec<f32> = model_derivatives.as_slice().to_vec();
        //dbg!(&derivatives);

        if running_average == 0.0 {
            running_average = val;
        }
        running_average = running_average * 0.99 + val * 0.01;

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
        //loop {}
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
