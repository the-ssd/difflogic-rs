use std::hint::black_box;

use hidden_from_enzyme::shared::{CONTEXT_WINDOW, FEATURES_PER_TOKEN, ModelConsts, VOCAB_SIZE};

pub fn run_model(
    parameters: &Vec<f32>,
    consts: ModelConsts, //parameters: ModelParameters,
                         //dup: &ModelParametersDuplicated,
                         //inputs: ModelInputs,
) -> f32 {
    let mut cost = 0.0;
    let mut model_output = [0.0f32; 256];
    //let model_ptr = &mut model_output;

    //model_output[0] = parameters.weights[0] * parameters.weights[1];
    /*for i in 0..FEATURES_PER_TOKEN * CONTEXT_WINDOW * 256 {
        let input_index = i % FEATURES_PER_TOKEN * CONTEXT_WINDOW;
        let out_index = i % 256;
        model_output[i % 256] +=
            parameters[i % FEATURES_PER_TOKEN * CONTEXT_WINDOW] * parameters[i + 1024];
    }*/
    for i in 0..256 {
        let mut output = 0.0;
        for j in 0..FEATURES_PER_TOKEN * CONTEXT_WINDOW {
            let weight = parameters[(i * FEATURES_PER_TOKEN * CONTEXT_WINDOW) + j + 1024]; // (i * FEATURES_PER_TOKEN * CONTEXT_WINDOW) +  j
            output += parameters[j] * weight;
        }

        model_output[i] = output;
    }

    /*model_output[consts.correct_byte] =
    parameters.inputs[0] * parameters.test[consts.correct_byte] + 1.0;*/

    let predictions = softmax(model_output);

    let output = -(predictions[consts.correct_byte] + f32::EPSILON).ln();
    if !output.is_finite() {
        dbg!(output, predictions, predictions[consts.correct_byte]);
    }
    output
}

fn softmax<const N: usize>(input: [f32; N]) -> [f32; N] {
    let max = *input
        .iter()
        .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap();

    let predictions = input.map(|x| (x - max).exp());
    let sum: f32 = predictions.iter().copied().sum(); //.reduce(|a, b| a + b).unwrap();
    predictions.map(|x| x / (sum + 1e-8))
}

fn sigmoid(input: f32) -> f32 {
    1.0 / (1.0 + (-input).exp())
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
