use rand::{
    RngExt, SeedableRng,
    rngs::{SmallRng, ThreadRng},
    seq::{IndexedRandom, IteratorRandom},
};
use rayon::{
    iter::{
        IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
        IntoParallelRefMutIterator, ParallelIterator,
    },
    slice::ParallelSliceMut,
};
use serde::{Deserialize, Serialize, de};
use tokenizers::{AddedToken, AddedVocabulary, Tokenizer};

use crate::shared::*;
use std::{error::Error, path::PathBuf, simd::i32x1, thread::Thread, time::Instant};

/*
Discretization:

1 input * ALTERNATIVES then funnel shift mask
Now for each bit we mask it, and or all of new bitvecs back into 1
now we have 2 bitvecs. First from prev layer and second we just made.

each pair of bit corecponds to a gate.

both inputs go though not. Then:
let not_a = !a;
let not_b = !b;

(not_a & not_b & lut[0]) |
(not_a &     b & lut[1]) |
(    a & not_b & lut[2]) |
(    a &     b & lut[3])

This is equivalent to how gates are computed during training.

*/

pub struct Runner {
    run_model: crate::Func,
    derivative: crate::DFunc,

    running_average: f32,
    running_average_train_acc: f32,
    accuracy: f32,
    start_time: Instant,

    parameters: Vec<f32>,
    derivatives: Vec<(Vec<f32>, Vec<IOType>, [Vec<f32>; 4])>,

    tokenizer: Tokenizer,
}

impl Runner {
    pub fn run(run_model: crate::Func, derivative: crate::DFunc) {
        let mut tokenizer = Tokenizer::from_file("tokenizer.json").unwrap();
        tokenizer.add_special_tokens(
            [
                "<|pad|>",
                ">>ABSTRACT<<",
                ">>INTRODUCTION<<",
                ">>SUMMARY<<",
                ">>COMMENT<<",
                ">>ANSWER<<",
                ">>QUESTION<<",
                ">>DOMAIN<<",
                ">>PREFIX<<",
                ">>SUFFIX<<",
                ">>MIDDLE<<",
                "<|finetune_right_pad_id|>",
                "<|start_header_id|>",
                "<|end_header_id|>",
                "<|eom_id|>",
                "<|eot_id|>",
                "<|begin_of_text|>",
                ">>TITLE<<",
                "<tool_response>",
                "</tool_response>",
                "<tool_call>",
                "</tool_call>",
                "<schema>",
                "</schema>",
                "<scratch_pad>",
                "</scratch_pad>",
                "<think>",
                "</think>",
                "<explanation>",
                "</explanation>",
                "<file_sep>",
                "<repo_name>",
                "<|im_end|>",
                "<|im_start|>",
                ">>UNUSED_119<<",
                ">>UNUSED_120<<",
                "<|system|>",
            ]
            .into_iter()
            .map(|x| AddedToken::from(x, true)),
        );
        assert_eq!(tokenizer.get_vocab_size(false), VOCAB_SIZE);
        // "<|begin_of_text|>",
        // "<|end_of_text|>",
        // "<|pad|>",

        //tokenizer.with_added_vocabulary(AddedVocabulary::new());
        Runner {
            run_model,
            derivative,

            running_average: 1.0,
            running_average_train_acc: (1.0 / 256.0),
            accuracy: 0.0,
            start_time: Instant::now(),

            parameters: get_parameters(),
            derivatives: vec![
                (
                    vec![0.0; MODEL_PARAMS],
                    vec![0.0 as _; INPUTS + OUTPUTS],
                    [
                        vec![0.0; GATES_PER_LAYER],
                        vec![0.0; GATES_PER_LAYER],
                        vec![0.0; GATES_PER_LAYER],
                        vec![0.0; GATES_PER_LAYER]
                    ]
                );
                TESTS_IN_A_BATCH
            ],

            tokenizer,
        }
        .adam_optimizer();
    }

    pub fn derivatives(&mut self, step: i32) {
        let start_time = Instant::now();

        let val = self
            .derivatives
            .par_iter_mut()
            .map(|(derivatives, io, tmp_storage)| {
                //let (input, output) = io.split_at_mut(INPUTS);
                let io = sample();
                // TODO: don't allocate a vec here
                /*let mut output_indices = (0..VOCAB_SIZE).sample(&mut rand::rng(), TEST_CASES);

                for input in input.iter_mut() {
                    *input = output_indices[0];
                }

                output.copy_from_slice(&output_indices);*/
                //let start = Instant::now();
                let val = (self.derivative)(&io, &self.parameters, derivatives, tmp_storage);
                //dbg!(start.elapsed());
                val
            })
            .reduce_with(|a, b| a + b)
            .unwrap();
        let run_dur = start_time.elapsed();

        // Sum elements from all vectors and put them into the first
        /*first.0.par_iter_mut().enumerate().for_each(|(i, x)| {
            let mut sum = *x;
            for j in others.iter() {
                sum += j.0[i];
            }
            // *x += others.iter().map(|x| x.0[i]).sum::<f32>();
            *x = sum / TESTS_IN_A_BATCH as f32;
        })*/

        /*
        .reduce(
            || (0.0, 0, vec![0.0; MODEL_PARAMS]),
            |(val1, c1, deriv1), (val2, c2, deriv2)| {
                (
                    val1 + val2,
                    c1 + c2,
                    deriv1
                        .into_iter()
                        .zip(deriv2.into_iter())
                        .map(|(a, b)| a + b)
                        .collect(),
                )
            },
        );
         */

        let val = val / TESTS_IN_A_BATCH as f32;
        //let correct = correct as f32 / TESTS_IN_A_BATCH as f32;

        /*if derivatives.iter().all(|x| *x == 0.0) {
            panic!("Error with Enzyme")
        }*/

        if step % 1000 == 0 {
            self.accuracy = test_model(self.run_model, &self.parameters, false);
        }

        self.running_average = self.running_average * 0.99 + val * 0.01;
        //self.running_average_train_acc = self.running_average_train_acc * 0.95 + correct * 0.05;

        println!("\n");
        println!("Current cost: {val}");
        println!("Average cost: {}", self.running_average);
        println!("Current accuracy: {}", self.accuracy);
        /*println!(
            "Average training accuracy: {}",
            self.running_average_train_acc * 100.0
        );*/
        //println!("Current parameters: {:?}...", &self.parameters[0..8]);
        //println!("Current derivatives: {:?}...", &derivatives[0..8]);
        println!("End to End time: {:?}", self.start_time.elapsed());
        self.start_time = Instant::now();
        println!(
            "Time to run a single item: {:?}; batch: {run_dur:?}",
            run_dur.div_f32(TESTS_IN_A_BATCH as f32)
        );
        println!("Current iteration: {step}");
    }

    pub fn adam_optimizer(&mut self) {
        let mut velocity = vec![0.0; MODEL_PARAMS];
        let mut variance = vec![0.0; MODEL_PARAMS];

        let mut table_indices = vec![0; (INPUTS + OUTPUTS) * TESTS_IN_A_BATCH];

        let beta1: f32 = 0.9;
        let beta2: f32 = 0.999;
        let alpha = 0.01; // 0.001
        let epsilon = 1e-8; // 1e-7
        //let epsilon = f64::EPSILON; // 1e-7
        let mut step = 0;

        let adam_step = |parameter: &mut f32,
                         derivative: &f32,
                         velocity: &mut f32,
                         variance: &mut f32,
                         step: i32| {
            if *derivative != 0.0 {
                *velocity = *velocity * beta1 + derivative * (1.0 - beta1);
                *variance = *variance * beta2 + derivative * derivative * (1.0 - beta2);

                let velocity = *velocity / (1.0 - beta1.powi(step) + epsilon);
                let variance = *variance / (1.0 - beta2.powi(step) + epsilon);

                *parameter = *parameter - (velocity / (variance.sqrt() + epsilon)) * alpha;
                if parameter.is_nan() {
                    panic!("Parameter is Nan");
                }
            }
        };

        println!("Starting...");
        loop {
            step += 1;
            self.derivatives(step);

            /*table_indices.clear();

            for (i, deriv) in self.derivatives.iter().enumerate() {
                let (inputs, outputs) = deriv.1.split_at(INPUTS);

                for input in inputs {
                    table_indices.push(*input);
                }
                for output in outputs {
                    table_indices.push(*output + VOCAB_SIZE);
                }
            }
            table_indices.sort();
            table_indices.dedup();

            for i in &table_indices {
                let start = i * EMBEDDING_DIMENSION + MODEL_PARAMS_WITHOUT_EMDEBBING;
                let end = (i + 1) * EMBEDDING_DIMENSION + MODEL_PARAMS_WITHOUT_EMDEBBING;
                //dbg!(i);

                let mut derivatives = [0.0; EMBEDDING_DIMENSION];
                for ((deriv, _, _)) in self.derivatives.iter() {
                    for i in 0..EMBEDDING_DIMENSION {
                        derivatives[i] += deriv[start + i];
                    }
                }

                let param = &mut self.parameters[start..end];
                let vel = &mut velocity[start..end];
                let var = &mut variance[start..end];
                for i in 0..EMBEDDING_DIMENSION {
                    adam_step(
                        &mut param[i],
                        &derivatives[i],
                        &mut vel[i],
                        &mut var[i],
                        step,
                    );
                }
            }*/

            let (first, others) = self.derivatives.split_at_mut(1);
            let first = &mut first[0];

            const CHUNK: usize = 64;
            first.0[..MODEL_PARAMS_WITHOUT_EMDEBBING]
                .par_chunks_exact_mut(CHUNK)
                .enumerate()
                .for_each(|(i, first)| {
                    for (other, _, _) in others.iter() {
                        let other = &other[i * CHUNK..(i + 1) * CHUNK];

                        for i in 0..first.len() {
                            first[i] += other[i];
                        }
                    }
                });
            let derivatives = &self.derivatives[0].0;

            (0..MODEL_PARAMS_WITHOUT_EMDEBBING)
                .into_par_iter()
                .zip(self.parameters.par_iter_mut())
                .zip(derivatives.par_iter())
                .zip(velocity.par_iter_mut())
                .zip(variance.par_iter_mut())
                .for_each(|(((((_, parameter), derivative)), velocity), variance)| {
                    adam_step(parameter, derivative, velocity, variance, step)
                });

            /*std::fs::write(
                "parameters.bin",
                postcard::to_allocvec(&parameters).unwrap(),
            )
            .unwrap();*/
        }
    }
}

pub fn sample() -> Vec<f32> {
    //let path = "dataset/CIFAR-10-images-master/train";
    let path = "dataset/mnist_png/training";
    let mut dirs = std::fs::read_dir(path).unwrap().collect::<Vec<_>>();

    dirs.sort_by_key(|x| x.as_ref().unwrap().file_name().into_string().unwrap());

    let (category, dir) = dirs
        .into_iter()
        .enumerate()
        .choose(&mut rand::rng())
        .unwrap();

    let image = std::fs::read_dir(dir.unwrap().path())
        .unwrap()
        .choose(&mut rand::rng())
        .unwrap()
        .unwrap();

    path_to_io(image.path(), category)
}

fn path_to_io(path: PathBuf, category: usize) -> Vec<f32> {
    let image = image::open(path).unwrap().into_luma8();
    //let image = image::open(path).unwrap().into_rgb8();
    assert_eq!(image.pixels().len(), INPUTS / 2); //  / 3

    let mut io = vec![0.0; INPUTS + OUTPUTS];
    let (inputs, outputs) = io.split_at_mut(INPUTS);

    for (i, p) in image.pixels().map(|x| x.0).flatten().enumerate() {
        //for (i, p) in image.into_raw().iter().enumerate() {
        //let byte = p.0[0];
        let byte = p;

        //let thing = byte / 64;
        let on = byte > 85;
        let on2 = byte > 170;
        let input = if on { 1.0 } else { 0.0 };
        let input2 = if on2 { 1.0 } else { 0.0 };

        //inputs[i] = input;
        inputs[i * 2 + 0] = input;
        inputs[i * 2 + 1] = input2;
    }
    // HACK:
    outputs[0] = category as f32;

    io
}

fn test_model(run_model: crate::Func, parameters: &Vec<f32>, all: bool) -> f32 {
    //let path = "dataset/CIFAR-10-images-master/train";
    let path = "dataset/mnist_png/training";
    let mut dirs = std::fs::read_dir(path).unwrap().collect::<Vec<_>>();

    dirs.sort_by_key(|x| x.as_ref().unwrap().file_name().into_string().unwrap());

    let (correct, total) = dirs
        .into_par_iter()
        .enumerate()
        .map(|(i, dir)| (i, std::fs::read_dir(dir.unwrap().path()).unwrap()))
        .map(|(category, dir)| {
            let mut correct = 0;
            let mut total = 0;
            assert!(all == false);
            let mut tmp_storage = vec![0.0; GATES_PER_LAYER];
            let mut tmp_storage2 = vec![0.0; GATES_PER_LAYER];

            let dir = dir.sample(&mut rand::rng(), 100);
            for file in dir {
                let io = path_to_io(file.unwrap().path(), category);
                let mut rng = SmallRng::from_rng(&mut rand::rng());

                let _ = run_model(&io, parameters, &mut tmp_storage, &mut tmp_storage2);
                let vec = &tmp_storage;
                let vec = &vec[0..10];

                if vec.iter().all(|x| vec[category] >= *x) {
                    correct += 1;
                }
                total += 1;
            }
            (correct, total)
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let accuracy = correct as f32 / total as f32 * 100.0;
    accuracy
}

/*pub fn run(normal: crate::Func, derivative: crate::DFunc) {
    /*let mut token_embeddings: Vec<[f32; FEATURES_PER_TOKEN]> = vec![[0.0; _]; VOCAB_SIZE];
    token_embeddings.fill_with(rand::random);*/

    let mut rng = &mut rand::rng();
    let mut running_average = 1.0;
    let mut running_average_train_acc = 0.1;
    let mut accuracy = 0.0;

    adam_optimizer(|step, parameters| {
        let start_time = Instant::now();

        let (val, correct, mut derivatives) = (0..TESTS_IN_A_BATCH)
            .into_par_iter()
            .map(|_| {
                let mut io = sample();

                let mut derivatives = vec![0.0; parameters.len()];
                let mut rng = SmallRng::from_rng(&mut rand::rng());
                /// This can cause issues, but subnormals are really bad for performance
                let (val, output) = derivative(&io, &parameters, &mut derivatives); /*unsafe {
                no_denormals::no_denormals(|| derivative(&io, &parameters, &mut derivatives))
                };*/
                let category = io[INPUTS] as usize;
                let correct;
                if output[0..10].iter().all(|x| output[category] >= *x) {
                    correct = 1;
                } else {
                    correct = 0;
                }

                (val, correct, derivatives)
            })
            .reduce(
                || (0.0, 0, vec![0.0; parameters.len()]),
                |(val1, c1, deriv1), (val2, c2, deriv2)| {
                    (
                        val1 + val2,
                        c1 + c2,
                        deriv1
                            .into_iter()
                            .zip(deriv2.into_iter())
                            .map(|(a, b)| a + b)
                            .collect(),
                    )
                },
            );

        let val = val / TESTS_IN_A_BATCH as f32;
        let correct = correct as f32 / TESTS_IN_A_BATCH as f32;

        for element in &mut derivatives {
            *element = *element / TESTS_IN_A_BATCH as f32;
        }
        let run_dur = start_time.elapsed();

        if derivatives.iter().all(|x| *x == 0.0) {
            panic!("Error with Enzyme")
        }

        /*if running_average < 0.1 {
            println!("Done training");
            return Err(());
        }*/

        if step % 1000 == 0 {
            accuracy = test_model(normal, parameters, false);
        }

        /*if !val.is_finite() {
            parameters.iter().for_each(|x| {
                if !x.is_finite() {
                    println!("Found error in parameters")
                }
            });
            panic!("Val = {val:?}");
        }*/

        running_average = running_average * 0.99 + val * 0.01;
        running_average_train_acc = running_average_train_acc * 0.95 + correct * 0.05;

        println!("\n");
        println!("Current cost: {val}");
        println!("Average cost: {running_average}");
        println!("Current (approx.) accuracy: {accuracy}");
        println!(
            "Average training accuracy: {}",
            running_average_train_acc * 100.0
        );
        println!("Current parameters: {:?}...", &parameters[0..8]);
        println!("Current derivatives: {:?}...", &derivatives[0..8]);
        println!(
            "Time to run a single item: {:?}; batch: {run_dur:?}",
            run_dur.div_f32(TESTS_IN_A_BATCH as f32)
        );
        println!("Current iteration: {step}");

        Ok(derivatives)
    });
}

fn adam_optimizer(mut func: impl FnMut(i32, &Vec<f32>) -> Result<Vec<f32>, ()>) {
    let mut parameters = get_parameters();
    let mut derivatives = vec![0.0; MODEL_PARAMS];
    let mut velocity = vec![0.0; MODEL_PARAMS];
    let mut variance = vec![0.0; MODEL_PARAMS];

    let beta1: f32 = 0.9;
    let beta2: f32 = 0.999;
    let alpha = 0.01; // 0.001
    let epsilon = 1e-8; // 1e-7
    //let epsilon = f64::EPSILON; // 1e-7

    println!("Starting...");
    let mut step = 1;
    loop {
        let Ok(derivatives) = func(step, &parameters) else {
            break;
        };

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
                panic!("Parameter is Nan");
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
*/
fn get_parameters() -> Vec<f32> {
    fn load_parameters() -> Result<Vec<f32>, Box<dyn Error>> {
        let params: Vec<f32> = postcard::from_bytes(&std::fs::read("parameters.bin")?)?;
        if params.len() != MODEL_PARAMS {
            return Err(Box::new(std::io::Error::other("different len")));
        }

        Ok(params)
    }

    load_parameters().unwrap_or_else(|_| {
        println!("Making new parameters");
        let mut params = vec![0.0; MODEL_PARAMS];
        params.fill_with(|| rand::random_range(0.0..1.0));

        let (parameters, gates_to_output) = params.split_at_mut(PARAMS_PER_LAYER * LAYERS);
        let (layers, []) = parameters.as_chunks_mut::<PARAMS_PER_LAYER>() else {
            panic!("slice didn't have even length")
        };

        for layer in layers {
            let (layer, _) = layer.split_at_mut(PARAMS_FOR_GATE * GATES_PER_LAYER);
            let (chunks, []) = layer.as_chunks_mut::<PARAMS_FOR_GATE>() else {
                panic!()
            };

            for chunk in chunks {
                for (i, c) in chunk.iter_mut().enumerate() {
                    let val = rand::random_range(0.8..1.0f32).sqrt();
                    // i % 2 == 1
                    if i > INPUTS_TO_GATES {
                        *c = -val;
                    } else {
                        *c = val;
                    }
                }
            }
        }

        params
    })
}
