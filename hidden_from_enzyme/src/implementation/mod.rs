use crate::inputs::*;

pub fn run(derivative: crate::DFunc) {
    dbg!("Test");
}
/*let function_standard = model::new();
let function_derivative = function_standard.to_adfn();
let differentiable_block =
    FunctionEngine::new(function_standard, function_derivative, ReverseAD::new());

let mut running_average = 0.0;

fn load_parameters(len: usize) -> Result<Vec<f64>, Box<dyn Error>> {
    let params: Vec<f64> = postcard::from_bytes(&std::fs::read("parameters.bin")?)?;
    if params.len() != len {
        return Err(Box::new(std::io::Error::other("different len")));
    }

    Ok(params)
}

let parameters = load_parameters(differentiable_block.num_inputs()).unwrap_or_else(|_| {
    println!("Parameters updated, making new once");
    let mut parameters = vec![0.0; differentiable_block.num_inputs()];
    parameters.fill_with(rand::random);
    parameters
});

/*let params = postcard::from_bytes(&std::fs::read("parameters.bin").unwrap_or_default())
.unwrap_or_else(|_| {
    println!("Making new parameters");
    let mut parameters = vec![0.0; differentiable_block.num_inputs()];
    parameters.fill_with(rand::random);
    parameters
});*/

println!("Starting...");
adam_optimizer(parameters, |params| {
    let start = Instant::now();
    let (val, derivatives) = differentiable_block.derivative(params);

    let run_dur = start.elapsed();

    let val = val[0];
    let derivatives = derivatives.as_slice().to_vec();

    if running_average == 0.0 {
        running_average = val;
    }
    running_average = running_average * 0.95 + val * 0.05;

    println!("\n");
    println!("Current cost: {val}");
    println!("Average cost: {running_average}");
    println!(
        "Current parameters: {:?}...",
        &params[FEATURES_PER_TOKEN * VOCAB_SIZE + 1..][0..8]
    );
    println!(
        "Current derivatives: {:?}...",
        &derivatives[FEATURES_PER_TOKEN * VOCAB_SIZE + 1..][0..8]
    );
    println!("Time to run: {run_dur:?}");

    (val, derivatives)
});*/

fn adam_optimizer(mut parameters: Vec<f64>, mut derivative: impl FnMut(&[f64]) -> (f64, Vec<f64>)) {
    let mut velocity = vec![0.0; parameters.len()];
    let mut variance = vec![0.0; parameters.len()];

    let beta1: f64 = 0.9;
    let beta2: f64 = 0.999;
    let alpha = 0.001; // 0.01
    let epsilon = 1e-8; // 1e-7
    //let epsilon = f64::EPSILON; // 1e-7

    let mut step = 1;
    loop {
        let (_val, derivetives) = derivative(&parameters);

        for i in 0..parameters.len() {
            // HACK: Fix for lookup table
            if derivetives[i] == 0.0 {
                continue;
            }

            velocity[i] = velocity[i] * beta1 + derivetives[i] * (1.0 - beta1);
            variance[i] = variance[i] * beta2 + derivetives[i] * derivetives[i] * (1.0 - beta2);

            let velocity = velocity[i] / (1.0 - beta1.powi(step) + epsilon);
            let variance = variance[i] / (1.0 - beta2.powi(step) + epsilon);

            parameters[i] = parameters[i] - (velocity / (variance.sqrt() + epsilon)) * alpha;
        }

        step += 1;

        std::fs::write(
            "parameters.bin",
            postcard::to_allocvec(&parameters).unwrap(),
        )
        .unwrap();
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
