use std::hint::black_box;

use hidden_from_enzyme::shared::{INPUTS, OUTPUTS};

pub fn run_model(
    io: &Vec<f32>,
    parameters: &Vec<f32>, //parameters: ModelParameters,
                           //dup: &ModelParametersDuplicated,
                           //inputs: ModelInputs,
) -> f32 {
    let (inputs, outputs) = io.split_at(INPUTS);

    let mut model_output = [0.0f32; OUTPUTS];

    for i in 0..OUTPUTS {
        for j in 0..INPUTS {
            let weight = parameters[(i * INPUTS) + j];
            model_output[i] += inputs[j] * weight;
        }
    }

    let mut cost = 0.0;
    for i in 0..OUTPUTS {
        //cost = cost + (parameters[INPUTS + i] - model_output[i]).abs().powi(2);
        cost = cost + (outputs[i] - model_output[i]).abs().powi(1);
    }
    //dbg!(&model_output[0..8]);

    cost / OUTPUTS as f32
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
