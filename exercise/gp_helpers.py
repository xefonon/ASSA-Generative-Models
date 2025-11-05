import torch
import gpytorch
import copy
from kernel_fncs import ExactGPModel, ComplexGPModel


def _train_exact(
    model, likelihood, X, y, iters: int, lr: float, jitter: float = 1e-4
) -> tuple:
    """
    Train an exact GP model with jitter handling.
    Args:
        model: GPyTorch GP model
        likelihood: GPyTorch likelihood
        X: Training inputs (torch tensor)
        y: Training targets (torch tensor)
        iters (int): Number of training iterations
        lr (float): Learning rate
        jitter (float, optional): Initial jitter for numerical stability. Defaults to 1e-4.
    Returns:
        tuple: Trained model and likelihood
    """
    model.train()
    likelihood.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    for i in range(iters):
        opt.zero_grad()
        try:
            with gpytorch.settings.cholesky_jitter(jitter):
                out = model(X)
                loss = -mll(out, y)
            loss.backward()
            opt.step()
        except (gpytorch.utils.errors.NotPSDError, RuntimeError) as e:
            if "not positive definite" in str(e).lower():
                jitter *= 5
                if jitter > 1e-2:
                    raise
                continue
            else:
                raise
    model.eval()
    likelihood.eval()
    return model, likelihood


def train_complex_or_independent(
    kernel, y_train_complex, X_train, device, iters=120, lr=0.02, base_noise=1e-2
) -> dict:
    """Train a complex GP model using either a block kernel or independent real/imag kernels.
    Args:
        kernel: GPyTorch kernel (either block or standard)
        y_train_complex: Complex training targets (numpy array)
        X_train: Training inputs (torch tensor)
        device: Torch device
        iters (int, optional): Number of training iterations. Defaults to 120.
        lr (float, optional): Learning rate. Defaults to 0.02.
        base_noise (float, optional): Initial noise level. Defaults to 1e-2.
    Returns:
        dict: Trained models and likelihoods
    """
    X_train = X_train.to(device)
    is_block = kernel.__class__.__name__ == "ComplexPlaneWaveKernel"

    if is_block:
        # Stack inputs and targets
        X_stacked = torch.cat([X_train, X_train], dim=0)
        y_stacked = torch.cat(
            [
                torch.tensor(y_train_complex.real, dtype=torch.float32),
                torch.tensor(y_train_complex.imag, dtype=torch.float32),
            ]
        ).to(device)

        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        likelihood.noise = torch.tensor(base_noise)
        model = ComplexGPModel(X_stacked, y_stacked, likelihood, kernel.to(device))
        model.mean_module = gpytorch.means.ZeroMean()
        model.covar_module = kernel.to(device)

        model, likelihood = _train_exact(
            model, likelihood, X_stacked, y_stacked, iters, lr
        )
        return {
            "type": "block",
            "model_real": model,
            "model_imag": None,
            "lik_real": likelihood,
            "lik_imag": None,
        }

    # Independent real/imag
    y_real = torch.tensor(y_train_complex.real, dtype=torch.float32).to(device)
    y_imag = torch.tensor(y_train_complex.imag, dtype=torch.float32).to(device)

    k_real = kernel.to(device)
    k_imag = copy.deepcopy(kernel).to(device)

    lik_r = gpytorch.likelihoods.GaussianLikelihood()
    lik_i = gpytorch.likelihoods.GaussianLikelihood()
    lik_r.noise = torch.tensor(base_noise)
    lik_i.noise = torch.tensor(base_noise)

    model_r = ExactGPModel(X_train, y_real, lik_r, k_real)
    model_i = ExactGPModel(X_train, y_imag, lik_i, k_imag)
    model_r.mean_module = gpytorch.means.ZeroMean()
    model_i.mean_module = gpytorch.means.ZeroMean()

    model_r, lik_r = _train_exact(model_r, lik_r, X_train, y_real, iters, lr)
    model_i, lik_i = _train_exact(model_i, lik_i, X_train, y_imag, iters, lr)

    return {
        "type": "independent",
        "model_real": model_r,
        "model_imag": model_i,
        "lik_real": lik_r,
        "lik_imag": lik_i,
    }


def predict_complex_or_independent(bundle, X_test, device) -> tuple:
    """Make predictions using a trained complex or independent GP model.
    Args:
        bundle: Dictionary containing trained models and likelihoods
        X_test: Test inputs (torch tensor)
        device: Torch device
    Returns:
        tuple: Predicted means and standard deviations for real and imaginary parts
    """
    X_test = X_test.to(device)
    if bundle["type"] == "block":
        n = X_test.shape[0]
        X_stack = torch.cat([X_test, X_test], dim=0)
        with (
            torch.no_grad(),
            gpytorch.settings.fast_pred_var(),
            gpytorch.settings.cholesky_jitter(1e-4),
        ):
            pred = bundle["lik_real"](bundle["model_real"](X_stack))
        mean = pred.mean
        l, u = pred.confidence_region()
        return mean[:n], mean[n:], 0.5 * (u[:n] - l[:n]), 0.5 * (u[n:] - l[n:])

    out = []
    for part in ["real", "imag"]:
        model = bundle[f"model_{part}"]
        lik = bundle[f"lik_{part}"]
        for jit in [1e-4, 5e-4, 1e-3]:
            try:
                with (
                    torch.no_grad(),
                    gpytorch.settings.fast_pred_var(),
                    gpytorch.settings.cholesky_jitter(jit),
                ):
                    pred = lik(model(X_test))
                break
            except (gpytorch.utils.errors.NotPSDError, RuntimeError):
                if jit == 1e-3:
                    raise
        m = pred.mean
        l, u = pred.confidence_region()
        s = 0.5 * (u - l)
        out.append((m, s))
    (m_r, s_r), (m_i, s_i) = out
    return m_r, m_i, s_r, s_i


def evaluate_models(models, X_test, true_real) -> list:
    """Evaluate multiple trained models on test data.
    Args:
        models: Dictionary of trained models
        X_test: Test inputs (torch tensor)
        true_real: True real part of test targets (torch tensor)
    Returns:
        list: Sorted list of tuples containing model name, RMSE, and mean stddev
    """
    true_real = true_real.to(X_test.device)
    stats = []
    for name, b in models.items():
        m_r, m_i, s_r, s_i = predict_complex_or_independent(b, X_test, X_test.device)
        rmse = torch.sqrt(torch.mean((m_r - true_real) ** 2)).item()
        stats.append((name, rmse, s_r.mean().item()))
    return sorted(stats, key=lambda x: x[1])
