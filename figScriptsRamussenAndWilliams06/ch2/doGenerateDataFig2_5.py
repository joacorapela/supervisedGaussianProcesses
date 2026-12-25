
import sys
import argparse
import json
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
    parser.add_argument("--l", type=float, help="kernel lengthscale",
                        default=1.0)
    parser.add_argument("--sf", type=float, help="kernel scale", default=1.0)
    parser.add_argument("--sn", type=float, help="kernel additive noise std",
                        default=0.1)
    parser.add_argument("--x", type=str, help="independent variable values",
                        default="[-8.0,-6.0,-5.5,-5.1,-4.5,-4.1,-2.0,-1.5,-1.0,0.3,0.8,1.0,2.5,2.6,4.2,4.25,4.9,6.0,6.5]")
    parser.add_argument("--resultsFilenamePattern", type=str,
                        help="results filename pattern",
                        default="results/dataFig2_5_l{:.2f}_sf{:.2f}_sn{:.2f}.npz")

    args = parser.parse_args()
    l = args.l
    sf = args.sf
    sn = args.sn
    x = [float(x_value) for x_value in json.loads(args.x)]
    results_filename = args.resultsFilenamePattern.format(l, sf, sn)

    mu = lambda x: 0

    muSample = buildMuSample(x=x, mu=mu)
    kSquaredExponential = supervisedGaussianProcesses.kernels.SquaredExponentialKernel()
    params = {"sf": sf, "l": l, "sn": sn}
    kSample = kSquaredExponential.buildKSample(x1=x, x2=x, params=params)
    y = np.random.multivariate_normal(mean=muSample, cov=kSample)
    np.savez(file=results_filename, x=x, y=y)

    fig = go.Figure()
    trace = go.Scatter(x=x, y=y)
    fig.add_trace(trace)
    fig.update_xaxes(title="x")
    fig.update_yaxes(title="y")

    fig.show()

    breakpoint()

if __name__=="__main__":
    main(sys.argv)

