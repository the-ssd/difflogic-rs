use std::hint::black_box;

use hidden_from_enzyme::shared::*;

pub fn run_model(
    io: &Vec<f32>,
    parameters: &Vec<f32>, //parameters: ModelParameters,
                           //dup: &ModelParametersDuplicated,
                           //inputs: ModelInputs,
) -> f32 {
    let (inputs, outputs) = io.split_at(INPUTS);

    let (mixers, parameters) = parameters.split_at(MIXERS);
    let (mix_params, []) = mixers.as_chunks::<INPUTS>() else {
        panic!("slice didn't have even length")
    };

    // FMA, Div, CMP (Float Land) <=To/From=> (Int Land) And, Or, Xor, Shift, CMP (==, Max value/index, < and >)
    // Done: FMA

    let mut total_entropy = 0.0;
    let mut entropy_sources = 0;
    let mut layer_output = [0.0f32; OUTPUTS];

    for i in 0..FMA_LAYER1 {
        // TODO: mix in constants
        let (a, ent1) = mix(inputs, mix_params[i * 3 + 0]);
        let (b, ent2) = mix(inputs, mix_params[i * 3 + 1]);
        let (c, ent3) = mix(inputs, mix_params[i * 3 + 2]);
        total_entropy += ent1 + ent2 + ent3;
        entropy_sources += 3;

        layer_output[i] = a * b + c;
    }

    let mut model_output = layer_output;
    //dbg!(&model_output[0..8]);
    let mut cost = 0.0;
    for i in 0..OUTPUTS {
        cost = cost + (outputs[i] - model_output[i]).abs().powi(1);
    }

    cost / OUTPUTS as f32 + (total_entropy / entropy_sources as f32) * 0.1
}

fn mix<const N: usize>(input: &[f32], parameters: [f32; N]) -> (f32, f32) {
    let parameters = softmax(parameters);

    let mut output = 0.0;
    for i in 0..N {
        output += input[i] * parameters[i];
    }

    (output, entropy(&parameters))
}

fn entropy(input: &[f32]) -> f32 {
    let mut entropy = 0.0;

    for i in input {
        entropy += -*i * i.ln()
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

/// Input must be between 0 and 1 for each float
fn and<const N: usize>(a: [f32; N], b: [f32; N]) -> [f32; N] {
    let mut output = [0.0; N];
    for i in 0..N {
        output[i] = a[i] * b[i];
    }
    output
}

/// Input must be between 0 and 1 for each float
fn or<const N: usize>(a: [f32; N], b: [f32; N]) -> [f32; N] {
    let mut output = [0.0; N];
    for i in 0..N {
        output[i] = a[i] + b[i] - a[i] * b[i];
    }
    output
}

/// Input must be between 0 and 1 for each float
fn xor<const N: usize>(a: [f32; N], b: [f32; N]) -> [f32; N] {
    let mut output = [0.0; N];
    for i in 0..N {
        output[i] = a[i] + b[i] - 2.0 * a[i] * b[i];
    }
    output
}
