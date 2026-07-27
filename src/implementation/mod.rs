use std::{hint::black_box, ops::Rem};

use hidden_from_enzyme::shared::*;

pub fn run_model(
    io: &Vec<f32>,
    parameters: &Vec<f32>, //parameters: ModelParameters,
                           //dup: &ModelParametersDuplicated,
                           //inputs: ModelInputs,
) -> f32 {
    let (inputs, outputs) = io.split_at(INPUTS);
    let (inputs, []) = inputs.as_chunks::<BITS_IN_INT>() else {
        panic!("slice didn't have even length")
    };

    let (outputs, []) = outputs.as_chunks::<BITS_IN_INT>() else {
        panic!("slice didn't have even length")
    };

    let (mixers, parameters) = parameters.split_at(MIXER_PARAMS_PER_LAYER * LAYERS);
    let (mix_params, []) = mixers.as_chunks::<PARAMS_FOR_MIXER>() else {
        panic!("slice didn't have even length")
    };

    // FMA, Div, CMP (Float Land) <=To/From=> (Int Land) And, Or, Xor, Not, Shift, CMP (==, Max value/index, < and >)
    // Done: And, Or, Xor

    let mut entropy = &mut (0.0, 0.0);

    let (mix_params, []) = mix_params.as_chunks::<{ MIXER_PARAMS_PER_LAYER / PARAMS_FOR_MIXER }>()
    else {
        panic!("slice didn't have even length {:?}", mix_params.len())
    };

    let mut layer_output = [[0.0; _]; _];
    run_layer(entropy, &mut layer_output, inputs, &mix_params[0]);

    for i in 1..LAYERS {
        let layer_clone = layer_output;
        run_layer(entropy, &mut layer_output, &layer_clone, &mix_params[i]);
        /*for (j, a) in layer_output.iter().enumerate() {
            if a.iter().any(|x| !x.is_finite()) {
                panic!("Error on layer: {i}, part: {j}")
            }
            if a.iter().any(|x| *x > 1.0 || *x < 0.0) {
                panic!("Out of range bit on: {i} {j}; {a:?}")
            }
        }*/
    }

    let mut model_output = layer_output;

    let mut cost = 0.0;
    let mut any_bit_is_wrong = 0.0;
    for i in 0..OUTPUT_INTS.min(model_output.len()) {
        for bit in 0..BITS_IN_INT {
            let diff = (outputs[i][bit] - model_output[i][bit]).abs();
            //cost += diff.powi(2) / 8.0;
            cost += diff.powi(1) / 16.0;

            if diff > 0.5 {
                any_bit_is_wrong += 1.0;
            }
        }
    }
    //dbg!(&model_output[0..8], entropy.0 / entropy.1, cost);

    // + any_bit_is_wrong
    let entropy_penalty = (entropy.0 / entropy.1) * 0.01;
    cost / OUTPUT_INTS as f32 //+ entropy_penalty
}

fn run_layer(
    entropy: &mut (f32, f32),
    layer_output: &mut [[f32; BITS_IN_INT]; OPERATIONS_PER_LAYER],
    inputs: &[[f32; BITS_IN_INT]],
    mix_params: &[[f32; PARAMS_FOR_MIXER]],
) {
    for i in 0..AND_PER_LAYER {
        let mut a = mix_ints(entropy, inputs, mix_params[i * 2 + 0]);
        let b = mix_ints(entropy, inputs, mix_params[i * 2 + 1]);

        and(&mut a, b);

        for bit in 0..BITS_IN_INT {
            // + f32::MIN_POSITIVE is to stop llvm from optimizing this into a memcpy
            // my life is sad
            layer_output[i][bit] = a[bit] + f32::MIN_POSITIVE; // and(a, b);
        }
    }

    for i in 0..OR_PER_LAYER {
        let mut a = mix_ints(entropy, inputs, mix_params[i * 2 + 0 + 2 * AND_PER_LAYER]);
        let b = mix_ints(entropy, inputs, mix_params[i * 2 + 1 + 2 * AND_PER_LAYER]);

        or(&mut a, b);

        for bit in 0..BITS_IN_INT {
            // + f32::MIN_POSITIVE is to stop llvm from optimizing this into a memcpy
            // my life is sad
            layer_output[AND_PER_LAYER + i][bit] = a[bit] + f32::MIN_POSITIVE; // and(a, b);
        }
    }

    for i in 0..XOR_PER_LAYER {
        let offset = AND_PER_LAYER + OR_PER_LAYER;
        let mut a = mix_ints(entropy, inputs, mix_params[i * 2 + 0 + offset * 2]);
        let b = mix_ints(entropy, inputs, mix_params[i * 2 + 1 + offset * 2]);

        xor(&mut a, b);

        for bit in 0..BITS_IN_INT {
            // + f32::MIN_POSITIVE is to stop llvm from optimizing this into a memcpy
            // my life is sad
            layer_output[offset + i][bit] = a[bit] + f32::MIN_POSITIVE; // and(a, b);
        }
    }
    for i in 0..PLUS_PER_LAYER {
        let offset = AND_PER_LAYER + OR_PER_LAYER + XOR_PER_LAYER;
        let mut a = mix_ints(entropy, inputs, mix_params[i * 2 + 0 + offset * 2]);
        let b = mix_ints(entropy, inputs, mix_params[i * 2 + 1 + offset * 2]);

        a = plus(a, b);

        for bit in 0..BITS_IN_INT {
            // + f32::MIN_POSITIVE is to stop llvm from optimizing this into a memcpy
            // my life is sad
            layer_output[offset + i][bit] = a[bit] + f32::MIN_POSITIVE; // and(a, b);
        }
    }
}

fn mix<const N: usize>(entropy: &mut (f32, f32), input: &[f32], parameters: [f32; N]) -> f32 {
    let parameters = softmax(parameters);

    let mut output = 0.0;
    for i in 0..N {
        output += input[i] * parameters[i];
    }
    entropy.0 += entropy_like(&parameters);
    entropy.1 += 1.0;

    output
}

fn mix_ints<const N: usize>(
    entropy: &mut (f32, f32),
    input: &[[f32; BITS_IN_INT]],
    mut parameters: [f32; N],
) -> [f32; BITS_IN_INT] {
    let (bits, mut parameters) = parameters.split_at_mut(BITS_IN_INT);

    softmax_mut(&mut parameters);

    let mut output = [0.0; BITS_IN_INT];

    for bit in 0..BITS_IN_INT {
        output[bit] = sigmoid(bits[bit]) * parameters[parameters.len() - 1];
    }

    for i in 0..parameters.len() - 1 {
        for bit in 0..BITS_IN_INT {
            let input = input[i][bit];
            assert!(input > -0.001 && input < 1.001, "input was: {input}");

            output[bit] += input * parameters[i];
        }
    }

    entropy.0 += entropy_real(&parameters);
    entropy.1 += 1.0;

    output
}

fn entropy_real(input: &[f32]) -> f32 {
    let mut entropy = 0.0;

    for i in input {
        entropy += -*i * i.ln()
    }

    entropy
}

// Not 100% sure this is faster
fn entropy_like(input: &[f32]) -> f32 {
    let mut entropy = 0.0;

    for i in input {
        // Grows quickly outside of 0 to 1
        // 1 in the middle, 0 at 0 and 1
        entropy += i.powi(2) * (i - 1.0).powi(2) * (1.0 / 0.0625)
    }

    entropy
}

fn softmax<const N: usize>(input: [f32; N]) -> [f32; N] {
    let max = *input
        .iter()
        .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap();

    let predictions = input.map(|x| (x - max).exp());
    let sum: f32 = predictions.iter().copied().sum(); //.reduce(|a, b| a + b).unwrap();
    predictions.map(|x| x / sum)
}

fn softmax_mut(values: &mut [f32]) {
    let max = *values
        .iter()
        .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap();

    for value in values.iter_mut() {
        *value = (*value - max).exp();
    }

    let sum: f32 = values.iter().copied().sum(); //.reduce(|a, b| a + b).unwrap();

    for value in values.iter_mut() {
        *value = *value / sum; // .max(f32::EPSILON)
    }
}

fn sigmoid(input: f32) -> f32 {
    1.0 / (1.0 + (-input).exp())
}

fn sigmoid_all(input: &mut [f32]) {
    for i in input {
        *i = sigmoid(*i);
    }
}

/*fn sigmoid_like(input: f32) -> f32 {
    1.0 / (1.0 + (input).abs())
}*/

fn greater(a: f32, b: f32) -> f32 {
    let temperature: f32 = 4.0;
    sigmoid(temperature * (a - b))
}

fn equal(a: f32, b: f32) -> f32 {
    let tolerance = 1.0f32;
    (-(a - b).powi(2) / (2.0 * tolerance.powi(2))).exp()
}

// For next functions input must be between 0 and 1 for each float

fn and<const N: usize>(a: &mut [f32; N], b: [f32; N]) {
    for i in 0..N {
        a[i] = a[i] * b[i];
        /*if !a[i].is_finite() {
            panic!("Error on bit: {i}, {}", b[i])
        }*/
    }
}

fn or<const N: usize>(a: &mut [f32; N], b: [f32; N]) {
    for i in 0..N {
        a[i] = a[i] + b[i] - a[i] * b[i];
    }
}

fn xor<const N: usize>(a: &mut [f32; N], b: [f32; N]) {
    for i in 0..N {
        a[i] = a[i] + b[i] - 2.0 * a[i] * b[i];
    }
}

fn plus<const N: usize>(a: [f32; N], b: [f32; N]) -> [f32; N] {
    let mut carry = 0.0;
    let mut output = [0.0; N];

    let mut xored = a;
    xor(&mut xored, b);
    let mut anded = a;
    and(&mut anded, b);

    for i in 0..N {
        let a = xored[i];
        let b = carry;
        output[i] = a + b - 2.0 * a * b;

        let a = anded[i];
        let b = carry * xored[i];
        carry = a + b - a * b;
    }

    output
}

/*
fn to_float<const N: usize>(a: [f32; N]) -> f64 {
    let mut output = 0.0;

    for i in 0..N {
        output += a[i] as f64 * 2.0f64.powi(i as i32)
    }

    output
}

fn from_float<const N: usize>(mut a: f64) -> [f32; N] {
    let mut output = [0.0f32; N];

    for i in 0..N {
        output[i] = (a % 2.0) as f32;
        a = (a - output[i] as f64) / 2.0;
    }

    output
}

fn mul<const N: usize>(a: [f32; N], b: [f32; N]) -> [f32; N] {
    let a = to_float(a);
    let b = to_float(b);

    from_float(a * b)
}
*/
