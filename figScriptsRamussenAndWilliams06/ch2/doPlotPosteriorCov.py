
import sys
import json
import argparse
import math
import numpy as np
import plotly.graph_objects as go


def buildKSample(x1, x2, k):
    K = np.empty((len(x1), len(x2)))
    K[:] = np.nan
    for i in range(len(x1)):
        for j in range(len(x2)):
            value = k(x1=x1[i], x2=x2[j])
            K[i, j] = value
    return K


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--x", type=str,
                        help="abscissa values for training data",
                        default="[-4.3, -3, -1.5, 0,  2]")
    parser.add_argument("--f", type=str,
                        help="ordinate values for training data",
                        default="[  -2,  0,    1, 2, -1]")
    parser.add_argument("--x_prime", type=str,
                        help=("abscissa values for covariance plot -- "
                              "we will plot cov(f(prediction), f(x_prime))"),
                        default="[-2.0, 1.0, 3.0]")
    parser.add_argument("--n_predictions", type=int,
                        help="number of predictions", default=100)
    parser.add_argument("--min_x_predictions", type=float,
                        help="minimum abscissa value for predictions",
                        default=-8.0)
    parser.add_argument("--max_x_predictions", type=float,
                        help="maximum abscissa value for predictions",
                        default=8.0)
    args = parser.parse_args()

    x = [float(x_value) for x_value in json.loads(args.x)]
    f = [float(f_value) for f_value in json.loads(args.f)]
    x_prime = [float(x_value) for x_value in json.loads(args.x_prime)]
    n_predictions = args.n_predictions
    min_x_predictions = args.min_x_predictions
    max_x_predictions = args.max_x_predictions

    # calculate posterior covariance
    kSquaredExponential = lambda x1, x2: math.exp(-0.5*((x1-x2)**2))

    x_star = np.linspace(start=min_x_predictions, stop=max_x_predictions, num=n_predictions)
    K_XX = buildKSample(x1=x, x2=x, k=kSquaredExponential)
    K_XstarX = buildKSample(x1=x_star, x2=x, k=kSquaredExponential)
    K_XstarXstar = buildKSample(x1=x_star, x2=x_star, k=kSquaredExponential)

    u = np.linalg.solve(a=K_XX, b=K_XstarX.T)
    posterior_cov = K_XstarXstar - np.dot(a=K_XstarX, b=u)

    # plot posterior covariance
    fig = go.Figure()
    trace = go.Heatmap(x=x_star, y=x_star, z=posterior_cov,
                       colorbar=dict(title="post. cov."))
    fig.add_trace(trace)
    for an_x in x:
        fig.add_vline(x=an_x)
        fig.add_hline(y=an_x)
    fig.update_xaxes(title="test input x*")
    fig.update_yaxes(title="test input x*")
    fig.update_layout(
        width=600,
        height=600,
    )
    fig.show()

    breakpoint()


if __name__=="__main__":
    main(sys.argv)

