use burn::{prelude::*, tensor::DeviceKind};
use clap::Parser;

/// Check the RTX 5090 Vulkan adapter with a sum of squares.
#[derive(Parser)]
struct Cli {}

fn main() {
    Cli::parse();
    let device = Device::vulkan(DeviceKind::DiscreteGpu(0));
    let adapter = device.identity().expect("Vulkan adapter identity");
    println!("Burn Vulkan adapter: {}", adapter.name);
    assert!(adapter.name.contains("RTX 5090"), "Expected an RTX 5090");

    let values = Tensor::<1>::from_floats([1.0, 2.0, 3.0], &device);
    let sum_of_squares: f32 = values.square().sum().into_scalar();
    assert_eq!(sum_of_squares, 14.0);
    println!("GPU sum of squares: {sum_of_squares}");
}
