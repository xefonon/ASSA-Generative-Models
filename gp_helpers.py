import torch
import gpytorch
import copy

def train_complex_or_independent(kernel, y_train_complex, X_train, device,
                                 iters=120, lr=0.02, base_noise=1e-2, max_noise=1e-1):
    is_block = kernel.__class__.__name__ == "ComplexPlaneWaveKernel"
    if is_block:
        X_stacked = torch.cat([X_train, X_train], dim=0).to(device)
        y_stacked = torch.cat([
            torch.tensor(y_train_complex.real, dtype=torch.float32),
            torch.tensor(y_train_complex.imag, dtype=torch.float32)
        ]).to(device)
        lik = gpytorch.likelihoods.GaussianLikelihood()
        lik.noise_covar.initialize(noise=base_noise)
        model = gpytorch.models.ExactGP.__subclasses__()[0](X_stacked, y_stacked, lik)  # expects ComplexGPModel already imported
        # Replace forward using provided kernel
        model.mean_module = gpytorch.means.ZeroMean()
        model.covar_module = kernel.to(device)
        model.train(); lik.train()
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(lik, model)
        for i in range(iters):
            opt.zero_grad()
            with gpytorch.settings.cholesky_jitter(1e-4):
                out = model(X_stacked)
                loss = -mll(out, y_stacked)
            loss.backward()
            opt.step()
        model.eval(); lik.eval()
        return {"type":"block","model_real":model,"model_imag":None,"lik_real":lik,"lik_imag":None}

    # Independent
    y_r = torch.tensor(y_train_complex.real, dtype=torch.float32)
    y_i = torch.tensor(y_train_complex.imag, dtype=torch.float32)
    k_real = kernel.to(device)
    k_imag = copy.deepcopy(kernel).to(device)

    def _train_one(y_vec, k_mod):
        lik = gpytorch.likelihoods.GaussianLikelihood()
        lik.noise_covar.initialize(noise=base_noise)
        lik.noise_covar.register_constraint("raw_noise",
            gpytorch.constraints.Interval(1e-4, max_noise))
        model = gpytorch.models.ExactGP.__subclasses__()[1](X_train.to(device), y_vec.to(device), lik)  # expects ExactGPModel imported
        model.mean_module = gpytorch.means.ZeroMean()
        model.covar_module = k_mod
        model.train(); lik.train()
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(lik, model)
        for i in range(iters):
            opt.zero_grad()
            try:
                with gpytorch.settings.cholesky_jitter(1e-4):
                    out = model(X_train.to(device))
                    loss = -mll(out, y_vec.to(device))
                loss.backward()
                opt.step()
            except RuntimeError as e:
                if "positive definite" in str(e):
                    break
                else:
                    raise
        model.eval(); lik.eval()
        return model, lik

    model_r, lik_r = _train_one(y_r, k_real)
    model_i, lik_i = _train_one(y_i, k_imag)
    return {"type":"independent","model_real":model_r,"model_imag":model_i,"lik_real":lik_r,"lik_imag":lik_i}

def predict_complex_or_independent(model_bundle, X_test, device):
    X_test = X_test.to(device)
    mtype = model_bundle["type"]
    if mtype == "block":
        n = X_test.shape[0]
        X_stack = torch.cat([X_test, X_test], dim=0)
        with torch.no_grad(), gpytorch.settings.fast_pred_var(), gpytorch.settings.cholesky_jitter(1e-4):
            pred = model_bundle["lik_real"](model_bundle["model_real"](X_stack))
        mean = pred.mean
        l,u = pred.confidence_region()
        return (mean[:n], mean[n:], 0.5*(u[:n]-l[:n]), 0.5*(u[n:]-l[n:]))
    # Independent
    out_parts = []
    for key in ["model_real","model_imag"]:
        for jitter in [1e-4,5e-4,1e-3]:
            try:
                with torch.no_grad(), gpytorch.settings.fast_pred_var(), gpytorch.settings.cholesky_jitter(jitter):
                    pred = model_bundle["lik_"+key.split("_")[1]](model_bundle[key](X_test))
                break
            except (gpytorch.utils.errors.NotPSDError, RuntimeError):
                if jitter == 1e-3: raise
        mean = pred.mean
        l,u = pred.confidence_region()
        std = 0.5*(u-l)
        out_parts.append((mean,std))
    (m_r,s_r),(m_i,s_i)=out_parts
    return m_r,m_i,s_r,s_i

def evaluate_models(models, X_test, true_real):
    stats = []
    for name, mb in models.items():
        m_r, m_i, s_r, s_i = predict_complex_or_independent(mb, X_test, X_test.device)
        rmse = torch.sqrt(torch.mean((m_r - true_real)**2)).item()
        stats.append((name, rmse, s_r.mean().item()))
    return sorted(stats, key=lambda x: x[1])