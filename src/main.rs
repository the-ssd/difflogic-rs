#![allow(unused)]
#![feature(autodiff)]
mod implementation;

use std::process::{Command, Stdio};

use hidden_from_enzyme::{DFunc, Func, shared::*};
use libloading::{Library, Symbol};
use rand::{SeedableRng, distr::weighted::WeightedIndex, rngs::SmallRng};

#[std::autodiff::autodiff_reverse(
    run_model_derivative_extra_args,
    Duplicated,
    Duplicated,
    Const,
    Duplicated,
    Const,
    Const,
    Active
)]
fn run_model_extra_args(
    tmp_storage: &mut [f32],
    tmp_storage2: &mut [f32],
    io: &[IOType],
    parameters: &[f32],
    rng: &mut SmallRng,
    nce_data: &(Vec<f32>, WeightedIndex<f32>),
) -> f32 {
    implementation::run_model(io, parameters, rng, nce_data, tmp_storage, tmp_storage2)
}

fn run_model(
    io: &[IOType],
    parameters: &[f32],
    tmp_storage1: &mut [f32],
    tmp_storage2: &mut [f32],
    nce_data: &(Vec<f32>, WeightedIndex<f32>),
) -> f32 {
    let rng = &mut SmallRng::from_rng(&mut rand::rng());
    run_model_extra_args(tmp_storage1, tmp_storage2, io, parameters, rng, nce_data)
}

fn run_model_derivative(
    io: &[IOType],
    parameters: &[f32],
    derivatives: &mut [f32],
    mut tmp_storage: &mut [Vec<f32>; 4],
    nce_data: &(Vec<f32>, WeightedIndex<f32>),
) -> f32 {
    let rng = &mut SmallRng::from_rng(&mut rand::rng());
    // All of this is to stop Enzyme from analyzing our large array
    let (tmp_storage1, tmp_storage) = tmp_storage.split_at_mut(1);
    let (tmp_storage2, tmp_storage) = tmp_storage.split_at_mut(1);
    let (tmp_storage3, tmp_storage) = tmp_storage.split_at_mut(1);
    let (tmp_storage4, _) = tmp_storage.split_at_mut(1);

    run_model_derivative_extra_args(
        &mut tmp_storage1[0],
        &mut tmp_storage2[0],
        &mut tmp_storage3[0],
        &mut tmp_storage4[0],
        io,
        parameters,
        derivatives,
        rng,
        nce_data,
        0.0,
    )
}

fn main() {
    let mut args = vec![
        "+nightly".into(),
        "build".into(),
        "--release".into(),
        "--target-dir".into(),
        std::fs::canonicalize("hidden_from_enzyme/target")
            .unwrap()
            .into_string()
            .unwrap(),
        "--".into(),
    ];
    args.append(&mut std::env::args().skip(1).collect::<Vec<_>>());

    let status = Command::new("cargo")
        .current_dir(std::fs::canonicalize("hidden_from_enzyme").unwrap())
        .env("RUSTFLAGS", "-C target-cpu=native")
        .args(args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .unwrap();

    if status.success() {
        let lib = unsafe {
            Library::new("hidden_from_enzyme/target/release/libhidden_from_enzyme.so").unwrap()
        };
        let run: Symbol<fn(Func, DFunc) -> ()> = unsafe { lib.get("run").unwrap() };

        run(run_model as _, run_model_derivative as _);
    }
}
