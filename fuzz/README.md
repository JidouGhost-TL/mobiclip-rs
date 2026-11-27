# mobiclip fuzz targets

cargo-fuzz layout. With nightly: `cargo fuzz run movie`. On stable (no nightly needed):

```sh
RUSTFLAGS="-Cpasses=sancov-module -Cllvm-args=-sanitizer-coverage-level=4 \
  -Cllvm-args=-sanitizer-coverage-inline-8bit-counters -Cllvm-args=-sanitizer-coverage-pc-table \
  -Cllvm-args=-sanitizer-coverage-trace-compares --cfg fuzzing -Cdebug-assertions -Coverflow-checks" \
  nice -n 10 cargo build --release --target x86_64-unknown-linux-gnu --bin movie
nice -n 10 target/x86_64-unknown-linux-gnu/release/movie corpus/movie SEEDS -max_total_time=1500 \
  -timeout=10 -rss_limit_mb=2048 -max_len=65536
```

`--target` keeps the coverage flags off build scripts. Seeds made from retail movies stay in the
external corpus, never in this repository; minimised crash inputs are synthetic and go to
`tests/hostile_input.rs`.
