use rand::{
    RngExt, SeedableRng,
    distr::weighted::WeightedIndex,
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
use std::{error::Error, path::PathBuf, thread::Thread, time::Instant};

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

    running_average_ppl: FPType,
    lowest_average_ppl: FPType,
    start_time: Instant,

    parameters: Vec<FPType>,

    tokenizer: Tokenizer,
    sources_tokenized: Vec<Vec<u32>>,
    nce_data: (Vec<FPType>, WeightedIndex<f32>),
}

impl Runner {
    pub fn run(run_model: crate::Func, derivative: crate::DFunc) {
        let mut tokenizer = Tokenizer::from_file("tokenizer.json").unwrap();
        let sources_tokenized: Vec<Vec<u32>> =
            postcard::from_bytes(include_bytes!("../../../datasets/sources_tokenized.bin"))
                .unwrap();
        /*tokenizer.add_special_tokens(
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
        );*/
        assert_eq!(tokenizer.get_vocab_size(false), VOCAB_SIZE);
        let nce_data: (Vec<f32>, WeightedIndex<f32>) =
            postcard::from_bytes(include_bytes!("../../../datasets/nce_data.bin")).unwrap();

        let log_q = nce_data.0.into_iter().map(|x| x as FPType).collect();

        Runner {
            run_model,
            derivative,

            running_average_ppl: TEST_CASES as FPType,
            lowest_average_ppl: FPType::INFINITY,
            start_time: Instant::now(),

            parameters: get_parameters(),

            tokenizer,
            sources_tokenized,
            nce_data: (log_q, nce_data.1),
        }
        .adam_optimizer();
    }

    fn sample(&self, io: &mut Vec<IOType>) {
        let rng = &mut rand::rng();
        io.fill(0 as _);
        let (input, output) = io.split_at_mut(INPUTS);

        /*(0..VOCAB_SIZE as u32).sample_fill(rng, output);

        for input in input.iter_mut() {
            *input = output[0];
        }*/

        let source = self.sources_tokenized.choose(rng).unwrap();
        let mut source_with_special = vec![];
        source_with_special.push(17); // start_of_text
        source_with_special.extend_from_slice(source);
        source_with_special.push(11); // end_of_text
        // 0 is padding (filled before)

        // TODO: add shifting the source window
        let len = CONTEXT_LENGTH.min(source_with_special.len());
        input[0..len].copy_from_slice(&source_with_special[..len]);
        output[0..len].copy_from_slice(&source_with_special[..len]);
        //dbg!(self.tokenizer.decode(input, false).unwrap());
        let len = (CONTEXT_LENGTH + 1).min(source_with_special.len());
        //output[0..len - 1].copy_from_slice(&source_with_special[1..len]);
        //assert_eq!(input[1], output[0]);
    }

    pub fn derivatives(
        &mut self,
        step: i32,
        derivatives: &mut Vec<(Vec<FPType>, Vec<IOType>, [Vec<FPType>; 4])>,
    ) {
        let start_time = Instant::now();

        let (cost, correct) = derivatives
            .par_iter_mut()
            .map(|(derivatives, io, tmp_storage)| {
                derivatives[..MODEL_PARAMS_WITHOUT_EMDEBBING].fill(0.0);
                self.sample(io);

                let val = unsafe {
                    no_denormals::no_denormals(|| {
                        (self.derivative)(
                            &io,
                            &self.parameters,
                            derivatives,
                            tmp_storage,
                            &self.nce_data,
                        )
                    })
                };
                /*let val = (self.derivative)(
                    &io,
                    &self.parameters,
                    derivatives,
                    tmp_storage,
                    &self.nce_data,
                );*/
                let (max, _) = tmp_storage[0][0..10]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap();

                let correct = if io[INPUTS] as usize == max { 1 } else { 0 };

                (val, correct)
            })
            .reduce_with(|a, b| (a.0 + b.0, a.1 + b.1))
            .unwrap();
        let run_dur = start_time.elapsed();

        let cost = cost / TESTS_IN_A_BATCH as FPType;
        let perplexity = cost.exp(); // / PFType::exp(1.0);
        let correct = correct as FPType / TESTS_IN_A_BATCH as FPType;

        /*if derivatives.iter().all(|x| *x == 0.0) {
            panic!("Error with Enzyme")
        }*/

        /*if step % 1000 == 0 {
            self.lowest_average_cost = test_model(self.run_model, &self.parameters, false);
        }*/

        self.running_average_ppl = self.running_average_ppl * 0.99 + perplexity * 0.01;
        //self.running_average_train_acc = self.running_average_train_acc * 0.95 + correct * 0.05;
        self.lowest_average_ppl = self.lowest_average_ppl.min(self.running_average_ppl);

        println!("\n");
        //println!("Current cost: {}", cost / (TESTS_IN_A_BATCH as PFType).ln());
        println!("Current PPL: {perplexity}");
        println!("Average PPL: {}", self.running_average_ppl);
        println!("Lowest average PPL: {}", self.lowest_average_ppl);
        /*println!(
            "Average training accuracy: {}",
            self.running_average_train_acc * 100.0
        );*/
        //println!("Current parameters: {:?}...", &self.parameters[0..8]);
        //println!("Current derivatives: {:?}...", &derivatives[0..8]);
        println!(
            "Time to run a single item: {:?}; batch: {run_dur:?}",
            run_dur.div_f32(TESTS_IN_A_BATCH as f32)
        );
        println!("Current iteration: {step}");
        println!("End to End time: {:?}", self.start_time.elapsed());
        self.start_time = Instant::now();
    }

    pub fn adam_optimizer(&mut self) {
        let mut derivatives: Vec<(Vec<FPType>, Vec<IOType>, [Vec<FPType>; 4])> = vec![
            (
                vec![0.0; MODEL_PARAMS],
                vec![0.0 as _; INPUTS + OUTPUTS],
                [
                    vec![0.0; TMP_SIZE],
                    vec![0.0; TMP_SIZE],
                    vec![0.0; TMP_SIZE],
                    vec![0.0; TMP_SIZE]
                ]
            );
            TESTS_IN_A_BATCH
        ];
        let mut velocity = vec![0.0; MODEL_PARAMS];
        let mut variance = vec![0.0; MODEL_PARAMS];

        let mut table_indices = vec![0; (INPUTS + OUTPUTS) * TESTS_IN_A_BATCH];

        let beta1: FPType = 0.9;
        let beta2: FPType = 0.999;
        let epsilon = 1e-7; // 1e-7
        //let epsilon = f64::EPSILON; // 1e-7
        let mut step = 0;

        let adam_step = |parameter: &mut FPType,
                         derivative: &FPType,
                         velocity: &mut FPType,
                         variance: &mut FPType,
                         step: i32| {
            if *derivative != 0.0 && !derivative.is_subnormal() {
                if !derivative.is_finite() {
                    panic!("Derivative is Nan");
                }

                *velocity = *velocity * beta1 + derivative * (1.0 - beta1);
                *variance = *variance * beta2 + derivative * derivative * (1.0 - beta2);

                let velocity = *velocity / (1.0 - beta1.powi(step) + epsilon);
                let variance = *variance / (1.0 - beta2.powi(step) + epsilon);
                //dbg!(velocity, variance);
                *parameter = *parameter
                    - (velocity / (variance.max(0.0).sqrt() + epsilon)).min(FPType::MIN_POSITIVE)
                        * ADAM_ALPHA;
                /*if (velocity / (variance.max(0.0).sqrt() + epsilon)) == 0.0 {
                    panic!("test");
                }*/
                if parameter.is_nan() {
                    panic!("Parameter is Nan");
                }
            }
        };

        println!("Starting...");
        loop {
            step += 1;
            self.derivatives(step, &mut derivatives);

            /*table_indices.clear();

            for (i, deriv) in derivatives.iter().enumerate() {
                let (inputs, outputs) = deriv.1.split_at(INPUTS);

                for input in inputs {
                    table_indices.push(*input);
                }
                for output in outputs {
                    table_indices.push(*output + VOCAB_SIZE as u32);
                }
            }
            table_indices.sort();
            table_indices.dedup();

            for i in &table_indices {
                let i = *i as usize;
                let start = i * EMBEDDING_DIMENSION + MODEL_PARAMS_WITHOUT_EMDEBBING;
                let end = (i + 1) * EMBEDDING_DIMENSION + MODEL_PARAMS_WITHOUT_EMDEBBING;

                let mut embedding_derivatives = [0.0; EMBEDDING_DIMENSION];
                /*self.derivatives
                .par_iter_mut()
                .map(|x| &mut x.0)
                .zip(derivatives.par_iter_mut().enumerate())
                .for_each(|(deriv, (i, out))| {
                    *out += deriv[start + i] / TESTS_IN_A_BATCH as PFType;
                    deriv[start + i] = 0.0;
                });*/

                for ((deriv, _, _)) in derivatives.iter_mut() {
                    for i in 0..EMBEDDING_DIMENSION {
                        embedding_derivatives[i] += deriv[start + i] / TESTS_IN_A_BATCH as PFType;
                        deriv[start + i] = 0.0;
                    }
                }

                let param = &mut self.parameters[start..end];
                let vel = &mut velocity[start..end];
                let var = &mut variance[start..end];
                for i in 0..EMBEDDING_DIMENSION {
                    adam_step(
                        &mut param[i],
                        &embedding_derivatives[i],
                        &mut vel[i],
                        &mut var[i],
                        step,
                    );
                }
            }*/

            let (first, others) = derivatives.split_at_mut(1);
            let first = &mut first[0];

            //const CHUNK: usize = 64;
            first
                .0 //[..MODEL_PARAMS_WITHOUT_EMDEBBING]
                //.par_chunks_exact_mut(CHUNK)
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, first)| {
                    for (other, _, _) in others.iter() {
                        //let other = &other[i * CHUNK..(i + 1) * CHUNK];

                        *first += other[i];
                        //for i in 0..first.len() {
                        //    first[i] += other[i];
                        //}
                    }
                    *first /= TESTS_IN_A_BATCH as FPType;
                });
            let derivatives = &derivatives[0].0;

            //(0..MODEL_PARAMS_WITHOUT_EMDEBBING)
            (0..MODEL_PARAMS)
                .into_par_iter()
                .zip(self.parameters.par_iter_mut())
                .zip(derivatives.par_iter())
                .zip(velocity.par_iter_mut())
                .zip(variance.par_iter_mut())
                .for_each(|(((((_, parameter), derivative)), velocity), variance)| {
                    adam_step(parameter, derivative, velocity, variance, step)
                });

            /*for i in 0..MODEL_PARAMS {
                let derivative: PFType =
                    derivatives.iter().map(|x| x.0[i]).sum::<PFType>() / derivatives.len() as PFType;

                adam_step(
                    &mut self.parameters[i],
                    &derivative,
                    &mut velocity[i],
                    &mut variance[i],
                    step,
                )
            }*/

            /*if step % 100 == 0 {
                std::fs::write(
                    "parameters.bin",
                    postcard::to_allocvec(&self.parameters).unwrap(),
                )
                .unwrap();
            }*/
        }
    }
}

/*
pub fn sample() -> Vec<PFType> {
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

fn path_to_io(path: PathBuf, category: usize) -> Vec<PFType> {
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
    outputs[0] = category as PFType;

    io
}

fn test_model(run_model: crate::Func, parameters: &Vec<PFType>, all: bool) -> PFType {
    //let path = "dataset/CIFAR-10-images-master/train";
    //let path = "dataset/mnist_png/training";
    let path = "dataset/mnist_png/testing";
    let mut dirs = std::fs::read_dir(path).unwrap().collect::<Vec<_>>();

    dirs.sort_by_key(|x| x.as_ref().unwrap().file_name().into_string().unwrap());

    let (correct, total) = dirs
        .into_par_iter()
        .enumerate()
        .map(|(i, dir)| (i, std::fs::read_dir(dir.unwrap().path()).unwrap()))
        .map(|(category, dir)| {
            let mut correct = 0;
            let mut total = 0;
            let mut tmp_storage = vec![0.0; GATES_PER_LAYER];
            let mut tmp_storage2 = vec![0.0; GATES_PER_LAYER];

            assert!(all == false);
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
    let accuracy = correct as PFType / total as PFType * 100.0;
    accuracy
}
*/
fn get_parameters() -> Vec<FPType> {
    fn load_parameters() -> Result<Vec<f32>, Box<dyn Error>> {
        let params: Vec<f32> = postcard::from_bytes(&std::fs::read("parameters.bin")?)?;
        if params.len() != MODEL_PARAMS {
            return Err(Box::new(std::io::Error::other("different len")));
        }

        Ok(params)
    }

    load_parameters()
        .map(|x| x.into_iter().map(|x| x as FPType).collect())
        .unwrap_or_else(|_| {
            println!("Making new parameters");
            let mut params = vec![0.0; MODEL_PARAMS];
            params.fill_with(|| rand::random_range(0.0..1.0f32) as FPType); // Embedding table mostly
            let (temperature, parameters) = params.split_at_mut(1);
            temperature[0] = INITIAL_TEMPERATURE;

            let (parameters, gates_to_output) = parameters.split_at_mut(PARAMS_PER_LAYER * LAYERS);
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
                        let val = rand::random_range(0.8..1.0f32).sqrt() as FPType;
                        // i % 2 == 1
                        if i > INPUTS_TO_GATES {
                            //if i % 2 == 1 {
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

/*
fn build_unigram_dist(
    sources_tokenized: &[Vec<u32>],
) -> (Vec<PFType>, rand::distr::weighted::WeightedIndex<PFType>) {
    let mut counts = vec![1.0PFType; VOCAB_SIZE]; // add-1 smoothing so no zero-prob tokens
    for source in sources_tokenized {
        for &tok in source {
            counts[tok as usize] += 1.0;
        }
    }
    // optional: raise to 0.75 power (word2vec-style) to flatten the distribution
    for c in counts.iter_mut() {
        *c = c.powf(0.75);
    }
    let total: PFType = counts.iter().sum();
    let log_q: Vec<PFType> = counts.iter().map(|c| (c / total).ln()).collect();
    let sampler = rand::distr::weighted::WeightedIndex::new(&counts).unwrap();
    (log_q, sampler)
}
*/
