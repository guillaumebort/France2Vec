use burn::prelude::*;

fn main() {
    let values = Tensor::<1>::from_floats([1.0, 2.0, 3.0], &Device::flex());
    let sum: f32 = values.sum().into_scalar();
    println!("Burn tensor sum: {sum}");
}
