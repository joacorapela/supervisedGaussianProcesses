
import sys
import argparse
import numpy as np
import plotly.graph_objects as go
import supervisedGaussianProcesses.kernels
import supervisedGaussianProcesses.core

def buildMuSample(x, mu):
    muSample = np.empty(len(x))
    for i in range(len(x)):
        muSample[i] = mu(x=x[i])
    return muSample


def main(argv):
    parser = argparse.ArgumentParser()

    parser.add_argument("--true_l", type=float,
                        help="true lengthscale value", default=1.0)
    parser.add_argument("--true_sf", type=float, help="true kernel scale", default=1.0)
    parser.add_argument("--true_sn", type=float, help="true kernel additive noise std",
                        default=0.1)
    parser.add_argument("--pred_l", type=float,
                        help="predictions lengthscale value", default=1.0)
    parser.add_argument("--pred_sf", type=float, help="predictions kernel scale", default=1.0)
    parser.add_argument("--pred_sn", type=float, help="predictions kernel additive noise std",
                        default=0.1)
    parser.add_argument("--n_x_star", type=int,
                        help="number of predictive values", default=500)
    parser.add_argument("--min_x_star", type=float,
                        help="minimum x predictive value", default=-10.0)
    parser.add_argument("--max_x_star", type=float,
                        help="maximum x predictive value", default=10.0)
    parser.add_argument("--dataFilenamePattern", type=str,
                        help="data filename pattern",
                        default="results/dataFig2_5_l{:.2f}_sf{:.2f}_sn{:.2f}.npz")
    parser.add_argument("--figFilenamePattern", type=str,
                        help="figure filename pattern",
                        default="figures/dataFig2_5_trueL{:.2f}_trueSf{:.2f}_trueS{:.2f}_predL{:.2f}_predSf{:.2f}_predSn{:.2f}.{{:s}}")

    args = parser.parse_args()
    true_l = args.true_l
    true_sf = args.true_sf
    true_sn = args.true_sn
    pred_l = args.pred_l
    pred_sf = args.pred_sf
    pred_sn = args.pred_sn
    n_x_star = args.n_x_star
    min_x_star = args.min_x_star
    max_x_star = args.max_x_star
    dataFilename = args.dataFilenamePattern.format(true_l, true_sf, true_sn)
    figFilenamePattern = args.figFilenamePattern.format(true_l, true_sf, true_sn,
                                          pred_l, pred_sf, pred_sn)

    mu = lambda x: 0
    loadRes = np.load(file=dataFilename)
    x = loadRes["x"]
    y = loadRes["y"]
    n = len(x)
    x_star = np.sort(np.random.uniform(low=min_x_star, high=max_x_star,
                                      size=n_x_star))
    params = {"sf": pred_sf, "l":pred_l, "sn":pred_sn}
    kSquaredExponential = supervisedGaussianProcesses.kernels.SquaredExponentialKernel()
    pred_posterior_mean, pred_posterior_cov = supervisedGaussianProcesses.core.predict(
        x=x, y=y, x_star=x_star, kernel=kSquaredExponential, params=params)

    gprMLL = supervisedGaussianProcesses.core.GPRMarginalLogLikelihood(
        x=x, y=y, kernel=kSquaredExponential)
    mll = gprMLL.eval(params=params)

    title = f"Marginal Log-Likelihood: {mll:.2f}"

    pred_posterior_std = np.sqrt(np.diag(pred_posterior_cov))
    ci95P_upper = pred_posterior_mean + 1.98 * pred_posterior_std
    ci95P_lower = pred_posterior_mean - 1.98 * pred_posterior_std

    fig = go.Figure()
    trace = go.Scatter(x=x, y=y, mode="lines+markers", name="training data")
    fig.add_trace(trace)
    trace = go.Scatter(x=x_star, y=pred_posterior_mean, mode="lines+markers",
                       name="predictions means",
                       line=dict(color="rgba(128, 128, 128, 1.0)"))
    fig.add_trace(trace)
    trace = go.Scatter(x=np.concatenate((x_star, x_star[::-1])),
                       y=np.concatenate((ci95P_lower, ci95P_upper[::-1])),
                       fill="toself",
                       fillcolor="rgba(128, 128, 128, 0.3)",
                       line=dict(color="rgba(128, 128, 128, 0.0)"),
                       name="predictions 95% CB")
    fig.add_trace(trace)
    fig.update_xaxes(title="x", range=(min(min(x_star), min(x)),
                                       max(max(x_star), max(x))))
    fig.update_yaxes(title="y")
    fig.update_layout(title=title)

    fig.write_html(figFilenamePattern.format("html"))
    fig.write_image(figFilenamePattern.format("png"))

    fig.show()

    breakpoint()

if __name__=="__main__":
    main(sys.argv)

