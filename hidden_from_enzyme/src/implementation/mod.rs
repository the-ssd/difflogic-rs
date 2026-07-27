use rand::{RngExt, SeedableRng, rngs::SmallRng, seq::IndexedRandom};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};

use crate::shared::*;
use std::{error::Error, thread::Thread, time::Instant};

pub fn sample() -> Vec<f32> {
    let mut io = vec![0.0; INPUTS + OUTPUTS];
    let (inputs, outputs) = io.split_at_mut(INPUTS);
    let (inputs, []) = inputs.as_chunks_mut::<BITS_IN_INT>() else {
        panic!("slice didn't have even length")
    };
    let (outputs, []) = outputs.as_chunks_mut::<BITS_IN_INT>() else {
        panic!("slice didn't have even length")
    };

    for i in inputs.iter_mut() {
        i.fill_with(|| if rand::random() { 1.0 } else { 0.0 });
    }

    outputs[0] = inputs[0];
    for i in 0..BITS_IN_INT {
        outputs[0][i] = outputs[0][i] + inputs[1][i] - 2.0 * outputs[0][i] * inputs[1][i];
        //outputs[0][i] = outputs[0][i] + inputs[1][i] - outputs[0][i] * inputs[1][i];
        //outputs[0][i] = outputs[0][i] * inputs[1][i];
    }

    io
}

pub fn run(derivative: crate::DFunc) {
    fn load_parameters() -> Result<Vec<f32>, Box<dyn Error>> {
        let params: Vec<f32> = postcard::from_bytes(&std::fs::read("parameters.bin")?)?;
        if params.len() != MODEL_PARAMS {
            return Err(Box::new(std::io::Error::other("different len")));
        }

        Ok(params)
    }

    let mut parameters = load_parameters().unwrap_or_else(|_| {
        println!("Making new parameters");
        let mut params = vec![0.0; MODEL_PARAMS];
        params.fill_with(|| rand::random_range(0.0..1.0));

        let (layers, []) = params.as_chunks_mut::<PARAMS_PER_LAYER>() else {
            panic!("slice didn't have even length")
        };

        for layer in layers {
            let (layer, _) = layer.split_at_mut(PARAMS_FOR_GATE * GATES_PER_LAYER);
            let (chunks, []) = layer.as_chunks_mut::<PARAMS_FOR_GATE>() else {
                panic!()
            };

            for chunk in chunks {
                for c in &mut chunk[..] {
                    *c = 0.1 + rand::random_range(-0.05..0.05);
                }

                for (i, c) in chunk.iter_mut().enumerate() {
                    if i % 2 == 1 {
                        continue;
                    }
                    *c = 0.9 + rand::random_range(-0.05..0.05);
                }
            }
        }

        params
    });

    /*let mut token_embeddings: Vec<[f32; FEATURES_PER_TOKEN]> = vec![[0.0; _]; VOCAB_SIZE];
    token_embeddings.fill_with(rand::random);*/

    let mut rng = &mut rand::rng();
    let mut running_average = 1.0;
    println!("Starting...");

    let mut derivatives = vec![0.0; MODEL_PARAMS];
    let mut velocity = vec![0.0; MODEL_PARAMS];
    let mut variance = vec![0.0; MODEL_PARAMS];

    let beta1: f32 = 0.9;
    let beta2: f32 = 0.999;
    let alpha = 0.05; // 0.001
    let epsilon = 1e-8; // 1e-7
    //let epsilon = f64::EPSILON; // 1e-7

    let mut step = 1;
    loop {
        let start_time = Instant::now();

        let (val, mut derivatives) = (0..TESTS_IN_A_BATCH)
            .into_par_iter()
            .map(|_| {
                let mut io = sample();

                let mut derivatives = vec![0.0; parameters.len()];
                /// This can cause issues, but subnormals are really bad for performance
                let val = unsafe {
                    no_denormals::no_denormals(|| derivative(&io, &parameters, &mut derivatives))
                };
                (val, derivatives)
            })
            .reduce(
                || (0.0, vec![0.0; parameters.len()]),
                |(val1, deriv1), (val2, deriv2)| {
                    (
                        val1 + val2,
                        deriv1
                            .into_iter()
                            .zip(deriv2.into_iter())
                            .map(|(a, b)| a + b)
                            .collect(),
                    )
                },
            );

        let val = val / TESTS_IN_A_BATCH as f32;
        for element in &mut derivatives {
            *element = *element / TESTS_IN_A_BATCH as f32;
        }

        if derivatives.iter().all(|x| *x == 0.0) {
            panic!("Error with Enzyme")
        }
        /*if !val.is_finite() {
            parameters.iter().for_each(|x| {
                if !x.is_finite() {
                    println!("Found error in parameters")
                }
            });
            panic!("Val = {val:?}");
        }*/

        let run_dur = start_time.elapsed();

        running_average = running_average * 0.99 + val * 0.01;

        println!("\n");
        println!("Current cost: {val}");
        println!("Average cost: {running_average}");
        println!("Current parameters: {:?}...", &parameters[0..8]);
        println!("Current derivatives: {:?}...", &derivatives[0..8]);
        println!(
            "Time to run a batch: {run_dur:?}; A single item: {:?}",
            run_dur.div_f32(TESTS_IN_A_BATCH as f32)
        );
        println!("Current iteration: {step}");

        for i in 0..parameters.len() {
            // HACK: for unused derivatives
            if derivatives[i] == 0.0 {
                continue;
            }

            velocity[i] = velocity[i] * beta1 + derivatives[i] * (1.0 - beta1);
            variance[i] = variance[i] * beta2 + derivatives[i] * derivatives[i] * (1.0 - beta2);

            let velocity = velocity[i] / (1.0 - beta1.powi(step) + epsilon);
            let variance = variance[i] / (1.0 - beta2.powi(step) + epsilon);

            parameters[i] = parameters[i] - (velocity / (variance.sqrt() + epsilon)) * alpha;
            if parameters[i].is_nan() {
                panic!();
            }
        }

        step += 1;

        /*std::fs::write(
            "parameters.bin",
            postcard::to_allocvec(&parameters).unwrap(),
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
