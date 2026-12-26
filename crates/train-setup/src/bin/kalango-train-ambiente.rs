//! See `train_setup::helper`.

fn main() {
    std::process::exit(train_setup::helper::main_entry(std::env::args_os().skip(1).collect()));
}
