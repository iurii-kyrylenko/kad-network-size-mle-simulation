use rand::{Rng, rngs::ThreadRng};
use std::io::{self, Write};

#[derive(Clone, Copy)]
struct Config {
    n_nodes: usize,
    k: usize,
    n_lookups: usize,
}

const N_SAMPLES: usize = 10_000;

const CONFIG: [Config; 30] = [
    Config { n_nodes: 25, k: 8, n_lookups: 10 },
    Config { n_nodes: 25, k: 20, n_lookups: 10 },
    Config { n_nodes: 25, k: 8, n_lookups: 20 },
    Config { n_nodes: 25, k: 20, n_lookups: 20 },
    Config { n_nodes: 25, k: 8, n_lookups: 40 },
    Config { n_nodes: 25, k: 20, n_lookups: 40 },

    Config { n_nodes: 100, k: 8, n_lookups: 10 },
    Config { n_nodes: 100, k: 20, n_lookups: 10 },
    Config { n_nodes: 100, k: 8, n_lookups: 20 },
    Config { n_nodes: 100, k: 20, n_lookups: 20 },
    Config { n_nodes: 100, k: 8, n_lookups: 40 },
    Config { n_nodes: 100, k: 20, n_lookups: 40 },

    Config { n_nodes: 1_000, k: 8, n_lookups: 10 },
    Config { n_nodes: 1_000, k: 20, n_lookups: 10 },
    Config { n_nodes: 1_000, k: 8, n_lookups: 20 },
    Config { n_nodes: 1_000, k: 20, n_lookups: 20 },
    Config { n_nodes: 1_000, k: 8, n_lookups: 40 },
    Config { n_nodes: 1_000, k: 20, n_lookups: 40 },

    Config { n_nodes: 10_000, k: 8, n_lookups: 10 },
    Config { n_nodes: 10_000, k: 20, n_lookups: 10 },
    Config { n_nodes: 10_000, k: 8, n_lookups: 20 },
    Config { n_nodes: 10_000, k: 20, n_lookups: 20 },
    Config { n_nodes: 10_000, k: 8, n_lookups: 40 },
    Config { n_nodes: 10_000, k: 20, n_lookups: 40 },

    Config { n_nodes: 100_000, k: 8, n_lookups: 10 },
    Config { n_nodes: 100_000, k: 20, n_lookups: 10 },
    Config { n_nodes: 100_000, k: 8, n_lookups: 20 },
    Config { n_nodes: 100_000, k: 20, n_lookups: 20 },
    Config { n_nodes: 100_000, k: 8, n_lookups: 40 },
    Config { n_nodes: 100_000, k: 20, n_lookups: 40 },
];

fn main() {
    let mut rng = rand::rng();

    for cfg in CONFIG {
        let Config {
            n_nodes,
            k,
            n_lookups,
        } = cfg;
        println!("n_nodes = {n_nodes}; k = {k}; n_lookups = {n_lookups}");

        let var_min = (1.0 / k as f64 - 1.0 / n_nodes as f64) / n_lookups as f64;
        let (var, bias) = simulate(cfg, &mut rng);
        let std_dev = var.sqrt();

        println!("var_min = {var_min:.5}; var = {var:.5}; std_dev = {std_dev:.5}; bias = {bias:.5}");
        println!();
    }
}

fn simulate(cfg: Config, rng: &mut ThreadRng) -> (f64, f64) {
    let mut var = 0.0;
    let mut bias = 0.0;

    for i in 1..=N_SAMPLES {
        if i % 100 == 0 {
            print!("\r{i} of {N_SAMPLES}");
            io::stdout().flush().unwrap();
        }

        let estimate = estimate(cfg, rng);
        let err = (estimate - cfg.n_nodes as f64) / cfg.n_nodes as f64;
        bias += err;
        var += err * err;
    }

    print!("\r");

    let bias = bias / N_SAMPLES as f64;
    let var = var / N_SAMPLES as f64 - bias * bias;

    (var, bias)
}

/// Calculate CRLB in https://www.wolframalpha.com/:
/// -1.0 / (N * (trigamma(n+1) - trigamma(n-k+1))), where N = 100, k = 8, n = 1000
///
/// Approximation at big n:
/// trigamma(n+1) - trigamma(n-k+1) =
///     - k/n^2
///     - ((k - 1) k)/n^3
///     - (k (2 k^2 - 3 k + 1))/(2 n^4)
///     - ((k - 1)^2 k^2)/n^5
///     + O((1/n)^6)
///
/// Approximation based on: trigamma(n+1) - trigamma(n-k+1) ~ d/dn ln(n/(n-k)):
/// trigamma(n+1) - trigamma(n-k+1) ~ -k / (n * (n - k))
/// Normalized CRLB = CRLB * (N / n^2) ~ (n - k) / (n * k) = (1/k - 1/n)
#[allow(dead_code)]
fn crlb(n: usize, k: usize, n_lookups: usize) -> f64 {
    let k = k as f64;
    // let n = n as f64;
    let n_lookups = n_lookups as f64;

    let del_trigamma = k / n.pow(2) as f64
        + (k - 1.0) * k / n.pow(3) as f64
        + k * (2.0 * k * k - 3.0 * k + 1.0) / (2.0 * n.pow(4) as f64)
        + (k - 1.0) * (k - 1.0) * k * k / n.pow(5) as f64;

    1.0 / (n_lookups * del_trigamma)
}

fn order_stat(n: usize, k: usize, rng: &mut ThreadRng) -> f64 {
    let mut samples: Vec<f64> = (0..n).map(|_| rng.random::<f64>()).collect();
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());

    samples[k - 1]
}

fn group_observations(order_stats: &[f64]) -> f64 {
    let sum: f64 = order_stats.iter().map(|x| (1.0 - x).ln()).sum();
    let size = order_stats.len() as f64;
    let result = (sum / size).exp();

    result
}

fn estimate(
    Config {
        n_nodes,
        k,
        n_lookups,
    }: Config,
    rng: &mut ThreadRng,
) -> f64 {
    let v: Vec<f64> = (0..n_lookups).map(|_| order_stat(n_nodes, k, rng)).collect();

    k as f64 / (1.0 - group_observations(&v))
}
