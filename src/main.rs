fn main() {
    let argv: Vec<String> = std::env::args().collect();
    std::process::exit(rabidity::cli::main(argv));
}
