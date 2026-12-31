use tetrabridge::Scalar;

#[derive(Clone, Copy, Debug)]
struct Foreign(u32);

impl Scalar for Foreign {
    const BYTE_SIZE: usize = 4;
}

fn main() {}
