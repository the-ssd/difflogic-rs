use std::hint::black_box;

use hidden_from_enzyme::shared::{
    CONTEXT_WINDOW, FEATURES_PER_TOKEN, ModelConsts, ModelTracked, VOCAB_SIZE,
};

pub fn run_model(
    parameters: &ModelTracked,
    consts: ModelConsts, //parameters: ModelParameters,
                         //dup: &ModelParametersDuplicated,
                         //inputs: ModelInputs,
) -> f32 {
    let mut cost = 0.0;
    let mut model_output = [0.0f32; 256];

    for i in 0..256 {
        for j in 0..FEATURES_PER_TOKEN * CONTEXT_WINDOW {
            model_output[i] = model_output[i]
                + parameters.inputs[j]
                    * parameters.test[(i * FEATURES_PER_TOKEN * CONTEXT_WINDOW) + j];
        }
    }

    //let predictions = softmax(model_output);

    -model_output[consts.correct_byte].ln()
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
