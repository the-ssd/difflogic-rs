#![feature(autodiff)]
#![allow(unused)]
//use std::{error::Error, time::Instant};

//use hidden_from_enzyme::*;
//use ad_trait::differentiable_function::ReverseAD;
//use ad_trait::function_engine::FunctionEngine;
//use core_algorithm::{ModelInputs, ModelParameters, ModelParametersDuplicated};

//use crate::model::{FEATURES_PER_TOKEN, VOCAB_SIZE};
mod implementation;

use hidden_from_enzyme::{ModelConsts, ModelTracked};
use libloading::{Library, Symbol};

// Active
//mod model;
#[std::autodiff::autodiff_reverse(run_model_derivative_extra_args, Duplicated, /*Duplicated,*/ Const, Active)]
fn run_model(
    parameters: &ModelTracked,
    consts: ModelConsts, //parameters: ModelParameters,
                         //dup: &ModelParametersDuplicated,
                         //inputs: ModelInputs,
) -> f32 {
    implementation::run_model(parameters, consts)
}

fn run_model_derivative(
    parameters: &ModelTracked,
    derivatives: &mut ModelTracked,
    consts: ModelConsts,
) -> f32 {
    run_model_derivative_extra_args(parameters, derivatives, consts, 0.0)
}

fn main() {
    let lib = unsafe {
        Library::new("hidden_from_enzyme/target/release/libhidden_from_enzyme.so").unwrap()
    };
    let run: Symbol<fn(fn(&ModelTracked, &mut ModelTracked, ModelConsts) -> f32) -> ()> =
        unsafe { lib.get("run").unwrap() };

    run(unsafe { run_model_derivative as _ });
}
