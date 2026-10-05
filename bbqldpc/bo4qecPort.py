import csv
import json
from pathlib import Path
import sys
import random
import pandas as pd
import os
import numpy as np
import pickle
import math
from datetime import datetime

from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.preprocessing import StandardScaler

import gpytorch
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.distributions import MultivariateNormal
from gpytorch.kernels import MaternKernel, ScaleKernel


from bbqldpc import BbCodeSpec, buildBbCode


from bbqldpc.BO_for_QECcodes.code_construction.code_construction import CSSCode
from bbqldpc.BO_for_QECcodes.bayesian_optimization.encoder import CSSEncoder
from bbqldpc.BO_for_QECcodes.bayesian_optimization.chaincomplexembedding import ChainComplexEmbedder


class QECRegressor(nn.Module):
    def __init__(self, embedder: nn.Module, d_model: int = 128):
        super().__init__()
        self.embedder = embedder
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(self, sample_views_list):
        z = self.embedder(sample_views_list)  # (B, d_model)
        return self.head(z)  # (B, 1)


class Encoder():
    def __init__(self, viewsInfo):
        self.encoder = CSSEncoder(viewsInfo, mode='relations')

    def encode_single(self, x):
        return self.encoder.encode(x)

    def encode(self,x):
        # x: B views
        encs = []
        for index, i in enumerate(x):
            try:
                e = self.encode_single(i)
                encs.append(e)
            except Exception as e:
                raise ValueError(f"Failed to encode sample {index}") from e
        return encs


class LogCoshLoss(nn.Module):
    def forward(self, y_pred, y_true):
        # y_pred, y_true: (B,) or (B,1)
        diff = y_pred - y_true
        # log(cosh(x)) = x + softplus(-2x) - ln(2)
        return torch.mean(diff + torch.nn.functional.softplus(-2.0 * diff) - math.log(2.0))


class ChainCodeDataset(Dataset):
    def __init__(self, codesPath: Path, saveDir: Path, targets: np.ndarray | None):
        self.codesPath = codesPath
        convertedCodesPath = saveDir / (codesPath.stem + "_chain.pkl")

        self.targets = targets

        manifest = json.load(open(self.codesPath))
        if os.path.exists(convertedCodesPath):
            self.convertedCodes = pickle.load(open(convertedCodesPath, "rb"))
        else:
            builtCodes = [buildBbCode(BbCodeSpec.fromDict(c)) for c in manifest["codes"]]
            self.convertedCodes = np.array([CSSCode(hx=builtCode.hx, hz=builtCode.hz) for builtCode in builtCodes])
            with open(convertedCodesPath, "wb") as f:
                pickle.dump(self.convertedCodes, f)

        # Convert code presentation to vector format
        # TODO, format picked to match this codebase and thus is not the same.
        #   We can't convert to what they actually use directly as we relax the
        #   x-y based construction ansatz here.
        self.X = np.stack([
            np.array([
                *code["shape"],
                *[p for point in code["a"] for p in point],
                *[p for point in code["b"] for p in point],
            ])
            for code in manifest["codes"]
        ])


    def __len__(self):
        return len(self.convertedCodes)

    def __getitem__(self, idx):
        return self.convertedCodes[idx], (self.targets[idx] if self.targets is not None else 0)


def getChainEmbedder(configPath: Path, *, dropout: float | None = None) -> tuple[Encoder, ChainComplexEmbedder]:
    conf = json.load(open(configPath))

    embedder = ChainComplexEmbedder(
        views_info=conf["viewsInfo"],
        d_model=conf.get("d_model", 128),  # you can tune
        num_layers=conf.get("num_layers", 4),  # you can tune
        view_aggr=conf.get("view_aggr", "sum"),
        num_bases=conf.get("num_bases", 4),  # basis decomposition for relation weights
        norm=conf.get("norm", "sym"),
        residual=conf.get("residual", True),
        self_loop=conf.get("self_loop", False),
        dropout=conf.get("dropout", 0.1) if dropout is None else dropout,
    )
    encoder = Encoder(conf["viewsInfo"])

    return encoder, embedder


class GaussianProcess_QEC(gpytorch.models.ExactGP):
    """
    ExactGP that:
      X (continuous/int design) --(encoder.encode)-> list[views]
      --> embedder(list) -> z in R^d
      --> GP mean(z), cov(z)
    """

    def __init__(self, train_x, train_y,
                 *,
                 likelihood: gpytorch.likelihoods.GaussianLikelihood,
                 kernel: gpytorch.kernels.Kernel,
                 encoder,               # callable: encode(X_batch) -> list of views
                 embedding: nn.Module,  # ChainComplexEmbedder
                 mean: str = 'constant',
                 mean_input: int = 64,
                 device=torch.device('cpu'),
                 code_dict: dict | None = None,
    ):
        # Keep the sample axis, including for a single training example.
        super().__init__(train_x, train_y.reshape(-1), likelihood)
        self.encoder = encoder            # Python callable (non-differentiable wrt X)
        self.embed = embedding            # nn.Module on device
        self.embed.to(device)

        # todo: for now assume we've seen all the relevant codes
        self.code_dict = {} if code_dict is None else code_dict

        d_model = next(self.embed.parameters()).shape[-1] if hasattr(self.embed, 'parameters') else 128
        d_model = getattr(self.embed, 'd_model', d_model)

        # Mean module
        if mean == 'zero':
            self.mean_module = gpytorch.means.ZeroMean()
        elif mean == 'constant':
            self.mean_module = gpytorch.means.ConstantMean()
        elif mean == 'linear':
            self.mean_module = gpytorch.means.LinearMean(input_size=d_model)
        elif mean == 'nn':
            # Small MLP mean head on top of z
            self.nn_mean = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, mean_input),
                nn.GELU(),
                nn.Linear(mean_input, 1),
            ).to(device)
            # wrap to a Mean that calls nn_mean
            class _NNMean(gpytorch.means.Mean):
                def __init__(self, head):
                    super().__init__(); self.head = head
                def forward(self, x):
                    return self.head(x).squeeze(-1)
            self.mean_module = _NNMean(self.nn_mean)
        else:
            self.mean_module = gpytorch.means.ConstantMean()

        self.covar_module = kernel

        self._cache_last_inputs = None
        self._cache_last_z = None

    def _x_to_z(self, codes: list) -> torch.Tensor:
        """
        Convert a batch of design vectors X (B, D) to embedding z (B, d_model).
        """
        # Move to CPU numpy for code constructor if needed
        sample_views_list = self.encoder(codes)            # list of views (len=B)
        # embedder.forward(list) packs internally and returns (B, d_model)
        z = self.embed(sample_views_list)                 # (B, d_model) on device
        return z

    def forward(self, X: torch.Tensor) -> MultivariateNormal:
        """
        Return latent f(X) distribution (MVN). GPyTorch's likelihood wraps this to p(y|X).
        """
        z = self._x_to_z([
            self.code_dict[tuple(x.tolist())]
            for x in X
        ])
        # cache
        self._cache_last_inputs = X
        self._cache_last_z = z

        mean_x = self.mean_module(z)
        covar_x = self.covar_module(z)
        return MultivariateNormal(mean_x, covariance_matrix=covar_x)

    def posterior(self, X: torch.Tensor):
        self.eval(); self.likelihood.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            # predictive distribution of y
            return self.likelihood(self(X))


@torch.no_grad()
def show_results(model, data_loader, encoder: Encoder, device: torch.device, desc: str, outputDir: Path = Path("temp")):
    was_training = model.training
    model.eval()
    try:
        return _show_results(model, data_loader, encoder, device, desc, outputDir)
    finally:
        model.train(was_training)


def _show_results(model, data_loader, encoder, device, desc, outputDir):

    mse_sum = 0.0
    n_total = 0
    y_all = []
    pred_all = []

    for x_batch, y_batch in data_loader:
        # Encode to list-of-views; do NOT move to device here
        sample_views_list = encoder.encode(x_batch)
        y_batch = y_batch.to(device).float().view(-1, 1)

        pred = model(sample_views_list)  # (B,1) on device
        mse_sum += torch.sum((pred - y_batch) ** 2).item()
        n_total += y_batch.size(0)

        y_all.append(y_batch.cpu())
        pred_all.append(pred.cpu())

    y_all = torch.cat(y_all, dim=0).view(-1)
    pred_all = torch.cat(pred_all, dim=0).view(-1)

    # Sorted visualization
    paired = list(zip(y_all.tolist(), pred_all.tolist()))
    paired.sort(key=lambda t: t[0])
    y_sorted = [t[0] for t in paired]
    p_sorted = [t[1] for t in paired]

    plt.figure(figsize=(10, 5))
    plt.plot(y_sorted, label='True')
    plt.plot(p_sorted, label='Predicted')
    plt.title("Prediction vs True (sorted by True)")
    plt.xlabel("Sample Index (sorted)")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    outputDir.mkdir(parents=True, exist_ok=True)
    plt.savefig(outputDir / f"train_gp_{desc}.png")
    plt.close()

    # Metrics
    mse = mse_sum / n_total
    var_y = torch.var(y_all, unbiased=False).item()
    nMSE = mse / (var_y + 1e-12)
    R2 = 1.0 - nMSE

    print(f"MSE: {mse:.6f}")
    print(f"R² Score: {R2:.4f}")
    return {"mse": mse, "r2": R2}


def set_all_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def custom_collate(batch: list[tuple]) -> tuple[list, torch.Tensor]:
    xs, ys = zip(*batch)
    return list(xs), torch.tensor(ys, dtype=torch.float32)


def fitChainEmbedding(configPath: Path, codesPath: Path, taskDir: Path, logTarget: np.ndarray, trainIndices: np.ndarray, validIndices: np.ndarray, seed: int, *, epochs: int = 200) -> dict:
    set_all_seeds(seed)

    fullDataset = ChainCodeDataset(codesPath, taskDir, logTarget)

    # Rescale targets
    # scaler = StandardScaler().fit(logTarget[trainIndices].reshape(-1, 1))
    # fullDataset.targets = scaler.transform(fullDataset.targets.reshape(-1, 1)).reshape(-1)

    encoder, embedder = getChainEmbedder(configPath)

    # Direct regressor
    model = QECRegressor(embedder, d_model=embedder.d_model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # split datasets
    trainLoader = DataLoader(
        Subset(fullDataset, trainIndices),
        batch_size=8, shuffle=True, collate_fn=custom_collate
    )
    validLoader = DataLoader(
        Subset(fullDataset, validIndices),
        batch_size=8, collate_fn=custom_collate
    )

    criterion = LogCoshLoss()
    # criterion = torch.nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    model.train()
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in trainLoader:
            sample_views_list = encoder.encode(x_batch)  # DO NOT .to(device); it's a list of dicts
            y_batch = y_batch.to(device).float().view(-1, 1)  # (B,1)

            optimizer.zero_grad()
            pred = model(sample_views_list)  # (B,1)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y_batch)

        avg = total_loss / len(trainLoader.dataset)
        history.append(avg)
        if epoch % 25 == 0 and epoch >= 1:
            show_results(model, trainLoader, encoder, device, desc=f"train_ep{epoch}", outputDir=taskDir / "training_plots")
            show_results(model, validLoader, encoder, device, desc=f"valid_ep{epoch}", outputDir=taskDir / "training_plots")
        print(f"Epoch {epoch + 1:>3d} | Loss: {avg:.6f}")

    # vis training
    plt.figure()
    plt.plot(history)
    plt.xlabel("iter"); plt.ylabel("Mean loss")
    plt.title("MLP training curve")
    plt.grid(True); plt.tight_layout()
    plotDir = taskDir / "training_plots"
    plotDir.mkdir(parents=True, exist_ok=True)
    plt.savefig(plotDir / "trained_chainMLP_loss.png")
    plt.close()

    return {
        "model": model,
        "encoder": encoder,
        "embedder": embedder,
        "training_loss": history,
        # "scaler": scaler
    }


def fitChainGP(configPath: Path, codesPath: Path, taskDir: Path, logTarget: np.ndarray, trainIndices: np.ndarray, validIndices: np.ndarray, seed: int, *, epochs: int = 200) -> dict:
    set_all_seeds(seed)
    device = torch.device("cpu")
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Convert codes into correct format
    fullDataset = ChainCodeDataset(codesPath, taskDir, logTarget)

    # Rescale targets
    # scaler = StandardScaler().fit(logTarget[trainIndices].reshape(-1, 1))
    # fullDataset.targets = scaler.transform(fullDataset.targets.reshape(-1, 1)).reshape(-1)

    # Build the GP model
    # Exact GP training and posterior conditioning must use the same embedding.
    encoder, embedder = getChainEmbedder(configPath, dropout=0.0)
    base = MaternKernel(nu=1.5, ard_num_dims=embedder.d_model)
    kernel = ScaleKernel(base)
    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device)

    # Extract the prior data
    trainX = torch.as_tensor(fullDataset.X[trainIndices], dtype=torch.float32, device=device)
    trainY = torch.as_tensor(fullDataset.targets[trainIndices], dtype=torch.float32, device=device)

    model = GaussianProcess_QEC(
        trainX,
        trainY,
        likelihood=likelihood,
        kernel=kernel,
        encoder=encoder.encode,
        embedding=embedder,
        mean="linear",
        mean_input=embedder.d_model,
        device=device,
        code_dict={
            tuple(x.tolist()): code
            for x,code in zip(torch.as_tensor(fullDataset.X), fullDataset.convertedCodes)
        }
    ).to(device)

    # Training
    model.train()
    model.likelihood.train()
    # parameter groups
    params_embed = list(model.embed.parameters())
    params_kernel = list(model.covar_module.parameters()) if hasattr(model, "covar_module") else []
    params_like = list(model.likelihood.parameters())
    params_mean = list(model.mean_module.parameters()) if hasattr(model, "mean_module") else []

    optimizer = torch.optim.AdamW([
        {'params': params_embed, 'lr': 4e-4},
        {'params': params_mean, 'lr': 1e-3},
        {'params': params_kernel, 'lr': 1e-3},
        {'params': params_like, 'lr': 2e-2},
    ])

    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    history = []
    for i in range(epochs):
        optimizer.zero_grad()
        output = model(trainX)            # MVN over latent f
        loss = -mll(output, trainY)
        loss.backward()
        optimizer.step()
        history.append(loss.item())

        if (i+1) % max(1, epochs//100) == 0:
            print(f"[{i+1:>4d}/{epochs}] nll={loss.item():.4f}, "
                  f"noise={model.likelihood.noise.item():.3e}")

    # vis training
    plt.figure()
    plt.plot(history)
    plt.xlabel("iter"); plt.ylabel("Neg. MLL")
    plt.title("GP training curve")
    plt.grid(True); plt.tight_layout()
    plotDir = taskDir / "training_plots"
    plotDir.mkdir(parents=True, exist_ok=True)
    plt.savefig(plotDir / "trained_chainGp_loss.png")
    plt.close()

    return {
        "model": model,
        "encoder": encoder,
        "embedder": embedder,
        "training_loss": history,
        # "scaler": scaler,
    }


def evalChainGP(modelState: dict, codesPath: Path, taskDir: Path) -> tuple[np.ndarray, np.ndarray]:
    model = modelState["model"]
    # scaler = modelState["scaler"]
    fullDataset = ChainCodeDataset(codesPath, taskDir, targets=None)
    if model.train_inputs[0].shape[-1] != fullDataset.X.shape[-1]:
        raise ValueError("Saved GP uses legacy code keys without lattice shape; retrain chainGp.")
    testX = torch.as_tensor(fullDataset.X, dtype=model.train_inputs[0].dtype, device=model.train_inputs[0].device)

    # update the code embedding dict:
    model.code_dict.update({
        tuple(x.tolist()): code
        for x,code in zip(testX, fullDataset.convertedCodes)
    })
    model.prediction_strategy = None  # code lookups may have changed since the last posterior

    # predictive distribution of y (test predictive)
    pred = model.posterior(testX)   # MultivariateNormal over y|X
    mean = pred.mean
    # descaled = scaler.inverse_transform(mean)
    var  = pred.variance

    return mean.detach().cpu().numpy(), var.detach().cpu().numpy()


def evalChainMLP(modelState: dict, codesPath: Path, taskDir: Path) -> np.ndarray:
    model = modelState["model"]
    encoder = modelState["encoder"]
    # scaler = modelState["scaler"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fullDataset = ChainCodeDataset(codesPath, taskDir, targets=None)

    loader = DataLoader(
        fullDataset, batch_size=16, shuffle=False, collate_fn=custom_collate
    )
    model.eval()
    all_preds = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            sample_views_list = encoder.encode(x_batch)  # DO NOT .to(device); it's a list of dicts
            pred = model(sample_views_list)  # (B,1)
            # descaled = scaler.inverse_transform(pred)
            # all_preds.append(torch.as_tensor(descaled))
            all_preds.append(pred)

    return torch.cat(all_preds, dim=0).reshape(-1).detach().cpu().numpy()
