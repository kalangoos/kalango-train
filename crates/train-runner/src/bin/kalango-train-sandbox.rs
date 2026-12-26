//! Isolates itself (no network, no keys, writes only in the run) and becomes the trainer: see `train_runner::sandbox`.

fn main() {
    std::process::exit(train_runner::sandbox::main_entry(std::env::args_os().skip(1).collect()));
}
