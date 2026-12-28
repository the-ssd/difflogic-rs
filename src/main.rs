#![allow(unused)]
#![feature(autodiff)]
#![feature(f16)]
#![feature(f32_from_f16)]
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
    tmp_storage: &mut [FPType],
    tmp_storage2: &mut [FPType],
    io: &[IOType],
    parameters: &[FPType],
    rng: &mut SmallRng,
    nce_data: &(Vec<FPType>, WeightedIndex<f32>),
) -> FPType {
    implementation::run_model(io, parameters, rng, nce_data, tmp_storage, tmp_storage2)
}

fn run_model(
    io: &[IOType],
    parameters: &[FPType],
    tmp_storage1: &mut [FPType],
    tmp_storage2: &mut [FPType],
    nce_data: &(Vec<FPType>, WeightedIndex<f32>),
) -> FPType {
    let rng = &mut SmallRng::from_rng(&mut rand::rng());
    run_model_extra_args(tmp_storage1, tmp_storage2, io, parameters, rng, nce_data)
}

fn run_model_derivative(
    io: &[IOType],
    parameters: &[FPType],
    derivatives: &mut [FPType],
    mut tmp_storage: &mut [Vec<FPType>; 4],
    nce_data: &(Vec<FPType>, WeightedIndex<f32>),
) -> FPType {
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
        "--lib".into(),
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
