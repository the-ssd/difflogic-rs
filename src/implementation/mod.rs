use std::mem;

use hidden_from_enzyme::shared::*;
use rand::{
    Rng, RngExt, SeedableRng,
    distr::{Distribution, weighted::WeightedIndex},
    rngs::SmallRng,
    seq::IteratorRandom,
};

/*

input => Embeddings for each token

ATTENTION_SIZE = hidden dimension divided by the number of heads

step 1:
Q, K V
size = Context window * ATTENTION_SIZE

Note: This is just a liniar layer. Can be replaced with ANF maybe?
1) Hamming distance between weights and Embedding xATTENTION_SIZE for each token
output: Context window x ATTENTION_SIZE

same for QKV

2) Hamming distance between Q and K

for each K 0..token_pos
    for each Q token_pos..
        hamming_distance(K[i], Q[j])


softmax

for each row in final attention matrix (i)
    let token;
    for each colom of V (j)
        v[i][0..j] dist attention[j][0..j]

Note: This is just a liniar layer. Can be replaced with ANF maybe?
projection:

each token uses the same weights
for each row after projection
    for waight in weights (HIDDEN_DIM size)
    distance (row, weights[i])

*/

pub fn run_model<'a>(
    io: &[IOType],
    parameters: &[FPType],
    true_rng: &mut SmallRng,
    nce_data: &(Vec<FPType>, WeightedIndex<f32>),
    mut layer_input: &'a mut [FPType],
    mut layer_output: &'a mut [FPType],
) -> FPType {
    let static_rng = &mut rand::rngs::SmallRng::seed_from_u64(42);
    let (inputs, outputs) = io.split_at(INPUTS);

    let (parameters, embeddings) = parameters.split_at(MODEL_PARAMS_WITHOUT_EMDEBBING);
    let (temperature, parameters) = parameters.split_at(1);
    let temperature = temperature[0];
    let (parameters, []) = parameters.as_chunks::<PARAMS_PER_LAYER>() else {
        panic!("slice didn't have even length")
    };

    let (embeddings, []) = embeddings.as_chunks::<EMBEDDING_DIMENSION>() else {
        panic!("slice didn't have even length")
    };
    let (tables, []) = embeddings.as_chunks::<VOCAB_SIZE>() else {
        panic!("slice didn't have even length")
    };
    let embedding = &tables[0];
    let unembedding = &tables[0];

    let (mut layer_input, _) = layer_input.as_chunks_mut::<EMBEDDING_DIMENSION>();
    let (mut layer_output, _) = layer_output.as_chunks_mut::<EMBEDDING_DIMENSION>();

    for (i, input) in inputs.iter().enumerate() {
        let embedding = &embedding[*input as usize];
        for j in 0..EMBEDDING_DIMENSION {
            layer_input[i][j] = sigmoid(embedding[j]);
        }
    }

    for i in 0..LAYERS {
        for i in 0..layer_input.len() {
            layer_output[i] = layer_input[i];
        }
        //run_layer2(static_rng, &parameters[i], layer_output, &layer_input);

        let tmp = layer_input;
        layer_input = layer_output;
        layer_output = tmp;
    }

    let layer_correct_output = layer_input;
    for (i, output) in outputs.iter().enumerate() {
        let embedding = &unembedding[*output as usize];
        for j in 0..EMBEDDING_DIMENSION {
            layer_correct_output[i][j] = sigmoid(embedding[j]);
        }
    }
    //(0..VOCAB_SIZE).sample_fill(true_rng, &mut test_ids);

    let mut total_cost = 0.0;
    for (i, output) in layer_output[0..CONTEXT_LENGTH].iter().enumerate() {
        let mut test_ids = [0; TEST_CASES];
        for i in 1..TEST_CASES {
            test_ids[i] = nce_data.1.sample(true_rng);
        }

        let correct_output = &layer_correct_output[i];
        /*if i == 0 {
            dbg!(output[0], correct_output[0], inputs[0], outputs[0]);
        }*/

        let mut dists = [0.0; TEST_CASES];

        for i in 1..TEST_CASES {
            //dbg!(nce_data.0[test_ids[i]]);
            dists[i] = (1.0 - hamming_distance(output, &unembedding[test_ids[i]]) * temperature)
                - nce_data.0[test_ids[i]] / 10.0; // / VOCAB_SIZE as PFType;
        }
        dists[0] = (1.0 - hamming_distance(output, correct_output) * temperature)
            - nce_data.0[outputs[i] as usize] / 10.0; // / VOCAB_SIZE as PFType;

        softmax_mut(&mut dists);
        total_cost -= dists[0].ln();
    }

    //dbg!(total_cost / CONTEXT_LENGTH as PFType);
    return total_cost / CONTEXT_LENGTH as FPType;
    //return -dists[0].ln(); // / -(1.0 / dists.len() as PFType).ln();

    /*let (inputs, outputs) = io.split_at(INPUTS);

    let mut entropy = &mut (0.0, 0.0);

    //let mut layer_output = &mut [[0.0; BITS_IN_INT]; GATES_PER_LAYER];
    run_layer(entropy, params_rng, 0, &parameters[0], layer_output, inputs);
    //dbg!(&layer_output);
    for i in 1..LAYERS {
        for (i, out) in layer_output2.iter_mut().enumerate() {
            *out = layer_output[i];
        }

        run_layer(
            entropy,
            params_rng,
            i,
            &parameters[i],
            layer_output,
            layer_output2,
        );
    }

    let mut model_output = layer_output;
    let mut categories = [0.0PFType; 10];

    /*for j in 0..10 {
        let mut sum = 0.0;
        for (i, out) in model_output.iter().enumerate() {
            let weight = gates_to_output[j * model_output.len() + i];
            let weight = sinusoidal_estimator(weight);
            sum += out * weight;
        }
        categories[j] = sum / model_output.len() as PFType;
    }*/

    let bits_per_category = model_output.len() / 10;
    let mut index = 0;
    let mut step = 0;
    for i in model_output.iter() {
        //assert!(*i >= 0.0 && *i <= 1.0);
        categories[index] += *i;
        step += 1;

        if step > bits_per_category {
            step = 0;
            index += 1;
        }
    }
    for category in categories.iter_mut() {
        *category /= (bits_per_category / 100) as PFType;
    }
    //dbg!(&categories);
    softmax_mut(&mut categories);
    model_output[0..10].copy_from_slice(&categories);

    let true_category = outputs[0] as usize;

    -categories[true_category].ln() / -(1.0 / 10.0PFType).ln()*/

    /*let mut cost = 0.0;
    for i in 0..OUTPUT_INTS.min(model_output.len()) {
        for bit in 0..BITS_IN_INT {
            let diff = (outputs[i][bit] - model_output[i][bit]).abs();
            cost += diff.powi(2) * 2.0;
            //cost += diff.powi(1);
        }
    }

    //dbg!(&model_output[0..8], entropy.0 / entropy.1, cost);

    cost / (OUTPUT_INTS * BITS_IN_INT / 2) as PFType //+ (entropy.0 / entropy.1) * 0.01*/
}

fn run_layer2(
    rng: &mut SmallRng,
    parameters: &[FPType],
    layer_output: &mut [FPType],
    inputs: &[FPType],
) {
    //
}

fn run_layer(
    entropy: &mut (FPType, FPType),
    rng: &mut SmallRng,
    layer_index: usize,
    parameters: &[FPType],
    layer_output: &mut [FPType],
    inputs: &[FPType],
    //mix_params: &[[PFType; PARAMS_FOR_MIXER]],
) {
    let (gate_parameters, alternative_connections) =
        parameters.split_at(GATES_PER_LAYER * PARAMS_FOR_GATE);
    let (gate_parameters, []) = gate_parameters.as_chunks::<PARAMS_FOR_GATE>() else {
        panic!()
    };
    let (alternative_connections, []) =
        alternative_connections.as_chunks::<{ CONNECTION_OPTIONS }>()
    else {
        panic!()
    };
    let (alternative_connections, []) = alternative_connections.as_chunks::<{ INPUTS_TO_GATES }>()
    else {
        panic!()
    };
    let mut alternative_connections = alternative_connections[0];
    // mix using alternative_connections
    for i in 0..INPUTS_TO_GATES {
        softmax_mut(&mut alternative_connections[i]);
    }
    /*if layer_index == 0 {
        dbg!(alternative_connections);
    }*/
    //let offset = 2usize.pow(layer_index as u32 + 1); // 82
    //let offset = (layer_index + 1).pow(2); // 75
    //let offset = std::PFType::consts::GOLDEN_RATIO.powi(layer_index as i32) as usize; // 67
    //let offset = (layer_index as PFType).powf(std::PFType::consts::GOLDEN_RATIO) as usize; // 68
    //let offset = layer_index * 2 + 1; // 68

    let mut offsets = &mut [0usize; INPUTS_TO_GATES * CONNECTION_OPTIONS];

    /*for i in INPUTS_TO_GATES..INPUTS_TO_GATES * CONNECTION_OPTIONS {
        offsets[i] = rng.random_range(1..inputs.len());
    }*/
    offsets[0] = 0;
    offsets[1] = rng.random_range(1..inputs.len());
    //offsets[2] = rng.random_range(1..inputs.len());
    //offsets[3] = rng.random_range(1..inputs.len());

    for gate_index in 0..GATES_PER_LAYER {
        let mut output = 0.0;

        for gate_param in 0..PARAMS_FOR_GATE {
            let mut row = 1.0;

            // for each bit of _i_ if it's 1 invert input to the gate
            for bit_select in 0..INPUTS_TO_GATES {
                let invert = (gate_param >> bit_select) & 1 == 1;

                let mut input = 0.0;

                for option in 0..CONNECTION_OPTIONS {
                    let index = option * INPUTS_TO_GATES + bit_select;
                    input += inputs[(gate_index + offsets[index]) % inputs.len()]
                        * alternative_connections[bit_select][option];
                }

                // [bit2 * INPUTS_TO_GATES + i] i from loop 0..ALTERNATIVE_CONNECTIONS;
                //let selected_connection = bit2;
                //let input = inputs[(gate_index + offsets[bit_select]) % inputs.len()];

                row *= if invert { 1.0 - input } else { input };
            }

            output += row * sinusoidal_estimator(gate_parameters[gate_index][gate_param])
        }
        //assert!(output >= 0.0 && output <= 1.0, "{output}");
        layer_output[gate_index] = output;
    }
}

fn mat_mul_mat<const N: usize>(a: &[[FPType; N]], b: &[[FPType; N]]) -> [[FPType; N]; N] {
    let mut output = [[0.0; _]; _];

    for i in 0..a.len() {
        output[i] = vec_mul_mat(&a[i], b);
    }

    output
}

fn vec_mul_mat<const N: usize>(a: &[FPType], b: &[[FPType; N]]) -> [FPType; N] {
    let mut output = [0.0; _];

    for (i, colom) in b.into_iter().enumerate() {
        let dist = hamming_distance(a, colom);
        output[i] = dist;
    }

    output
}

/// Rescaled to [0, 1]
fn hamming_distance(a: &[FPType], b: &[FPType]) -> FPType {
    // XNOR + popcnt
    a.iter()
        .zip(b.iter())
        .map(|(a, b)| 1.0 - (a + b - 2.0 * a * b)) // 1.0 -
        .sum::<FPType>()
        / a.len() as FPType
}

/*
fn mix<const N: usize>(entropy: &mut (PFType, PFType), input: &[PFType], parameters: [PFType; N]) -> PFType {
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
    entropy: &mut (PFType, PFType),
    input: &[[PFType; BITS_IN_INT]],
    mut parameters: [PFType; N],
) -> [PFType; BITS_IN_INT] {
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
*/

fn entropy_real(input: &[FPType]) -> FPType {
    let mut entropy = 0.0;

    for i in input {
        entropy += -*i * i.ln()
    }

    entropy
}

// Not 100% sure this is faster
fn entropy_like(input: &[FPType]) -> FPType {
    let mut entropy = 0.0;

    for i in input {
        // Grows quickly outside of 0 to 1
        // 1 in the middle, 0 at 0 and 1
        entropy += i.powi(2) * (i - 1.0).powi(2) * (1.0 / 0.0625)
    }

    entropy
}

fn softmax<const N: usize>(input: [FPType; N]) -> [FPType; N] {
    let max = *input
        .iter()
        .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap();

    let predictions = input.map(|x| (x - max).exp());
    let sum: FPType = predictions.iter().copied().sum(); //.reduce(|a, b| a + b).unwrap();
    predictions.map(|x| x / sum)
}

fn softmax_mut(values: &mut [FPType]) {
    let max = *values
        .iter()
        .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap();

    for value in values.iter_mut() {
        *value = (*value - max).exp();
    }

    let sum: FPType = values.iter().copied().sum(); //.reduce(|a, b| a + b).unwrap();
    for value in values.iter_mut() {
        *value = *value / sum; // .max(PFType::EPSILON)
    }
}

fn sigmoid(input: FPType) -> FPType {
    1.0 / (1.0 + (-input).exp())
}

fn sigmoid_all(input: &mut [FPType]) {
    for i in input {
        *i = sigmoid(*i);
    }
}

// 0 to 1
fn sinusoidal_estimator(input: FPType) -> FPType {
    0.5 + 0.5 * (input * std::f32::consts::FRAC_PI_2 as FPType).sin()
}

/*fn sigmoid_like(input: PFType) -> PFType {
    1.0 / (1.0 + (input).abs())
}*/

fn greater(a: FPType, b: FPType) -> FPType {
    let temperature: FPType = 4.0;
    sigmoid(temperature * (a - b))
}

fn equal(a: FPType, b: FPType) -> FPType {
    let tolerance = 1.0 as FPType;
    (-(a - b).powi(2) / (2.0 * tolerance.powi(2))).exp()
}

// For next functions input must be between 0 and 1 for each float

fn and<const N: usize>(a: &mut [FPType; N], b: [FPType; N]) {
    for i in 0..N {
        a[i] = a[i] * b[i];
        /*if !a[i].is_finite() {
            panic!("Error on bit: {i}, {}", b[i])
        }*/
    }
}

fn or<const N: usize>(a: &mut [FPType; N], b: [FPType; N]) {
    for i in 0..N {
        a[i] = a[i] + b[i] - a[i] * b[i];
    }
}

fn xor<const N: usize>(a: &mut [FPType; N], b: [FPType; N]) {
    for i in 0..N {
        a[i] = a[i] + b[i] - 2.0 * a[i] * b[i];
    }
}

fn plus<const N: usize>(a: [FPType; N], b: [FPType; N]) -> [FPType; N] {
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
fn to_float<const N: usize>(a: [PFType; N]) -> f64 {
    let mut output = 0.0;

    for i in 0..N {
        output += a[i] as f64 * 2.0f64.powi(i as i32)
    }

    output
}

fn from_float<const N: usize>(mut a: f64) -> [PFType; N] {
    let mut output = [0.0PFType; N];

    for i in 0..N {
        output[i] = (a % 2.0) as PFType;
        a = (a - output[i] as f64) / 2.0;
    }

    output
}

fn mul<const N: usize>(a: [PFType; N], b: [PFType; N]) -> [PFType; N] {
    let a = to_float(a);
    let b = to_float(b);

    from_float(a * b)
}
*/
