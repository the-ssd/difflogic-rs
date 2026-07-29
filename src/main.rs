#![allow(unused)]
#![feature(autodiff)]
mod implementation;

use std::process::{Command, Stdio};

use hidden_from_enzyme::{DFunc, Func, shared::*};
use libloading::{Library, Symbol};

#[std::autodiff::autodiff_reverse(
    run_model_derivative_extra_args,
    Duplicated,
    Duplicated,
    Const,
    Duplicated,
    Active
)]
fn run_model_extra_args(
    tmp_storage: &mut [f32],
    tmp_storage2: &mut [f32],
    io: &Vec<f32>,
    parameters: &Vec<f32>,
) -> f32 {
    implementation::run_model(tmp_storage, tmp_storage2, io, parameters)
}

fn run_model(io: &Vec<f32>, parameters: &Vec<f32>) -> (f32, Vec<f32>) {
    let mut tmp_storage = vec![0.0; GATES_PER_LAYER];
    let mut tmp_storage2 = vec![0.0; GATES_PER_LAYER];
    (
        run_model_extra_args(&mut tmp_storage, &mut tmp_storage2, io, parameters),
        tmp_storage,
    )
}

fn run_model_derivative(
    io: &Vec<f32>,
    parameters: &Vec<f32>,
    derivatives: &mut Vec<f32>,
) -> (f32, Vec<f32>) {
    // All of this is to stop Enzyme from analyzing our large array
    let mut tmp_storage = vec![0.0; GATES_PER_LAYER];
    let mut tmp_storage2 = vec![0.0; GATES_PER_LAYER];
    let mut tmp_storage3 = vec![0.0; GATES_PER_LAYER];
    let mut tmp_storage4 = vec![0.0; GATES_PER_LAYER];

    (
        run_model_derivative_extra_args(
            &mut tmp_storage,
            &mut tmp_storage2,
            &mut tmp_storage3,
            &mut tmp_storage4,
            io,
            parameters,
            derivatives,
            0.0,
        ),
        tmp_storage,
    )
}

fn main() {
    let status = Command::new("cargo")
        .current_dir(std::fs::canonicalize("hidden_from_enzyme").unwrap())
        .env_remove("RUSTFLAGS")
        .args(&[
            "+nightly",
            "build",
            "--release",
            "--target-dir",
            &std::fs::canonicalize("hidden_from_enzyme/target")
                .unwrap()
                .into_string()
                .unwrap(),
        ])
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
