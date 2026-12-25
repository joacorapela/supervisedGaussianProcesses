
import numpy as np

def predict(x, y, x_star, kernel, params):
    kXX = kernel.buildKSample(x1=x, x2=x, params=params)
    kXStarX = kernel.buildKSample(x1=x_star, x2=x, params=params)
    kXStarXStar = kernel.buildKSample(x1=x_star, x2=x_star, params=params)
    v = np.linalg.solve(a=kXX, b=y)
    pred_posterior_mean = np.dot(a=kXStarX, b=v)
    u = np.linalg.solve(a=kXX, b=kXStarX.T)
    pred_posterior_cov = kXStarXStar-np.dot(a=kXStarX, b=u)
    return pred_posterior_mean, pred_posterior_cov


class GPRMarginalLogLikelihood(object):
    def __init__(self, x, y, kernel):
        self._x = x
        self._y = y
        self._kernel = kernel

    def _computeKyInvAndLogDet(self, params):
        ky = self._kernel.buildKSample(x1=self._x, x2=self._x, params=params)
        self._kyInv = np.linalg.inv(a=ky)
        (_, self._logdetKy) = np.linalg.slogdet(a=ky)
        self._lastParams = params

    def eval(self, params):
        # K_y^-1 * y = u
        # y = K_y * u
        # y.T * K_y^-1 * y = y.T * u

        n = len(self._y)
        ky = self._kernel.buildKSample(x1=self._x, x2=self._x, params=params)
        u = np.linalg.solve(a=ky, b=self._y)
        answer = -0.5*np.dot(a=self._y, b=u)
        (_, logdetKy) = np.linalg.slogdet(a=ky)
        answer = answer - 0.5*logdetKy - n/2* np.log(2*np.pi)

        return answer


    def evalGradient(self, params):
        ky = self._kernel.buildKSample(x1=self._x, x2=self._x, params=params)
        kyInv = np.linalg.inv(a=ky)
        alpha = np.dot(a=kyInv, b=self._y)
        kyGrad = self._kernel.buildKSampleGrad(x1=self._x, x2=self._x,
                                               params=params)
        # kyGradValues = list(kyGrad.values())
        # gradValues = np.empty(len(params))
        grad = np.empty(len(params))
        matrixConst = np.outer(a=alpha, b=alpha)-kyInv
        for i in range(len(kyGrad)):
            grad[i] = .5*np.trace(np.matmul(matrixConst, kyGrad[i]))
        return grad

    def evalWithGradient(self, params):
        value = self.eval(params=params)
        grad = self.evalGradient(params=params)
        answer = {}
        answer['value'] = value
        answer['grad'] = grad
        return answer
