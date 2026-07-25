#![allow(unused)]
#![feature(autodiff)]
mod implementation;

use std::process::{Command, Stdio};

use hidden_from_enzyme::{DFunc, shared::*};
use libloading::{Library, Symbol};

#[std::autodiff::autodiff_reverse(run_model_derivative_extra_args, Duplicated, /*Duplicated,*/ Const, Active)]
fn run_model(
    parameters: &Vec<f32>,
    consts: ModelConsts, //parameters: ModelParameters,
                         //dup: &ModelParametersDuplicated,
                         //inputs: ModelInputs,
) -> f32 {
    implementation::run_model(parameters, consts)
}

fn run_model_derivative(
    parameters: &Vec<f32>,
    derivatives: &mut Vec<f32>,
    consts: ModelConsts,
) -> f32 {
    run_model_derivative_extra_args(parameters, derivatives, consts, 0.0)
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
        let run: Symbol<fn(DFunc) -> ()> = unsafe { lib.get("run").unwrap() };

        run(run_model_derivative as _);
    }
}
