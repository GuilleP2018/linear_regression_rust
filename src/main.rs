use core::f64;

use ndarray::prelude::*;
use ndarray_rand::RandomExt;
use rand_distr::Normal;
use plotters::prelude::*;


fn generate_data(n: usize) -> (Array1<f64>, Array1<f64>) {
    let x = Array ::linspace(0., 10., n);
    let noise = Array::random(n, Normal::new(0.0, 1.0).unwrap());
    let y = 3.0 * &x + 2.0 + noise;
    (x, y)
}

fn predict(x: &Array1<f64>, m: f64, b: f64) -> Array1<f64> {
    m * x + b
}

fn mean_squared_error(y_true: &Array1<f64>, y_pred: &Array1<f64>) -> f64 {
    ((y_true - y_pred).mapv(|v| v.powi(2))).mean().unwrap()
}

fn train(x: &Array1<f64>, y: &Array1<f64>, lr: f64, epochs: usize) -> (f64, f64) {
    let mut m = 0.0;
    let mut b = 0.0;
    let n = x.len() as f64;

    for epoch in 0..epochs {
        let y_pred = predict(x, m, b);
        let error = &y_pred - y;

        let dm = (2.0/n) * (x * &error).sum();
        let db =  (2.0/n) * error.sum();

        m -= lr * dm;
        b -= lr * db;

        if epoch % 100 == 0 {
            let loss = mean_squared_error(y, &y_pred);
            println!("Epoch {epoch}: loss = {loss:.4}, m = {m:.4}, b = {b:.4}");
        }
    }
    (m, b)
}

fn plot_results(x: &Array1<f64>, y: &Array1<f64>, m:f64, b: f64) -> Result<(), Box<dyn std::error::Error>> {
    let root_area = BitMapBackend::new("regression.png", (800,600)).into_drawing_area();
    root_area.fill(&WHITE)?;

    let x_min = x.fold(f64::INFINITY, |a, &b| a.min(b));
    let x_max = x.fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let y_min = y.fold(f64::INFINITY, |a, &b| a.min(b));
    let y_max = y.fold(f64::NEG_INFINITY, |a, &b| a.max(b));

    let mut chart = ChartBuilder::on(&root_area)
        .caption("Linear Regression with ndarray", ("sans-serif",30))
        .margin(20)
        .x_label_area_size(40)
        .y_label_area_size(40)
        .build_cartesian_2d(x_min..x_max, y_min..y_max)?;

    chart.configure_mesh().draw()?;

    chart.draw_series(
        x.iter()
            .zip(y.iter())
            .map(|(&xv, &yv)| Circle::new((xv,yv), 3, RED.filled())),
    )?;

    let line_points: Vec<(f64, f64)> = (0..100)
        .map(|i|{
            let xv = x_min + (x_max - x_min) * (i as f64 / 99.0);
            let yv = m * xv + b;
            (xv, yv)
        })
        .collect();

    chart.draw_series(LineSeries::new(line_points, &BLUE))?;

    Ok(())

}

fn main() {
    let (x, y) = generate_data(100);
    let (m, b) = train(&x, &y, 0.01, 1000);

    println!("Learned model: y = {:.3}x + {:.3}", m, b);

    plot_results(&x, &y, m, b).unwrap();
    println!("Plot saved to Regression.png")
}
