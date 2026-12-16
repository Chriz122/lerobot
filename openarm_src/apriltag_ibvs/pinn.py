"""Physics-informed local image dynamics and their camera-velocity Jacobian."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from .geometry import interaction

TIME_SCALE = 0.10
SPEED_SCALE = (0.02, 0.02, 0.02, 0.20, 0.20, 0.20)
WIDTH = 64
TOKENS = 4
HEADS = 4
JACOBIAN_LIMIT = 0.25
DATA_HUBER_PX = 2.0


def image_velocity(points: torch.Tensor, depth: torch.Tensor, twist: torch.Tensor) -> torch.Tensor:
    """Evaluate the point interaction model on batched Torch tensors."""
    x, y = points.unbind(dim=-1)
    vx, vy, vz, wx, wy, wz = twist.unsqueeze(-2).unbind(dim=-1)
    return torch.stack(
        (
            (-vx + x * vz) / depth + x * y * wx - (1 + x.square()) * wy + y * wz,
            (-vy + y * vz) / depth + (1 + y.square()) * wx - x * y * wy - x * wz,
        ),
        dim=-1,
    )


class Wavelet(nn.Module):
    """Learn a weighted combination of sine and cosine per hidden unit."""

    def __init__(self, width: int):
        """Initialize both wavelet coefficients to one."""
        super().__init__()
        self.sin_weight = nn.Parameter(torch.ones(width))
        self.cos_weight = nn.Parameter(torch.ones(width))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Apply the learned trigonometric activation."""
        return self.sin_weight * value.sin() + self.cos_weight * value.cos()


class Attention(nn.Module):
    """Multi-head dot-product attention with forward-mode differentiation support."""

    def __init__(self):
        """Create four projections for scaled dot-product attention."""
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key = nn.Linear(WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, WIDTH)
        self.output = nn.Linear(WIDTH, WIDTH)

    def forward(self, query: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """Attend from the given query tokens to the source sequence."""

        def heads(value: torch.Tensor) -> torch.Tensor:
            return value.unflatten(-1, (HEADS, WIDTH // HEADS)).transpose(-2, -3)

        scores = heads(self.query(query)) @ heads(self.key(source)).transpose(-1, -2)
        weights = (scores / (WIDTH // HEADS) ** 0.5).softmax(dim=-1)
        return self.output((weights @ heads(self.value(source))).transpose(-2, -3).flatten(-2))


class TemporalNet(nn.Module):
    """Predict a residual with a short pseudo-time encoder and decoder."""

    def __init__(self, input_size: int, output_size: int):
        """Set up the token embedding, attention and residual head."""
        super().__init__()
        self.embedding = nn.Linear(input_size, WIDTH)
        self.enc_activation = Wavelet(WIDTH)
        self.enc_attention = Attention()
        self.enc_feedforward = nn.Sequential(nn.Linear(WIDTH, WIDTH), Wavelet(WIDTH), nn.Linear(WIDTH, WIDTH))
        self.dec_activation = Wavelet(WIDTH)
        self.dec_attention = Attention()
        self.dec_feedforward = nn.Sequential(nn.Linear(WIDTH, WIDTH), Wavelet(WIDTH), nn.Linear(WIDTH, WIDTH))
        self.output = nn.Linear(WIDTH, output_size)
        self.register_buffer("offsets", torch.arange(TOKENS) * 0.25)

    def forward(self, context: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Decode the token at the requested time from four encoder tokens."""
        tokens = self.embedding(
            torch.cat(
                (
                    context.unsqueeze(1).expand(-1, TOKENS, -1),
                    (t + self.offsets).unsqueeze(-1),
                ),
                dim=-1,
            )
        )
        enc = tokens + self.enc_attention(self.enc_activation(tokens), self.enc_activation(tokens))
        enc = enc + self.enc_feedforward(enc)
        query = tokens[:, :1]
        dec = query + self.dec_attention(self.dec_activation(query), enc)
        return self.output((dec + self.dec_feedforward(dec)).squeeze(1))


class ResidualMLP(nn.Module):
    """Map the normalized state and time to a Jacobian correction."""

    def __init__(self, input_size: int, output_size: int):
        """Build the embedding, residual block and matrix head."""
        super().__init__()
        self.embedding = nn.Linear(input_size, WIDTH)
        self.block = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.Tanh(), nn.Linear(WIDTH, WIDTH))
        self.output = nn.Linear(WIDTH, output_size)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Project the embedded input plus its residual to the output."""
        hidden = self.embedding(value).tanh()
        return self.output(hidden + self.block(hidden))


class ImagePINN(nn.Module):
    """Predict local normalized image features around an analytic motion prior."""

    def __init__(self, kind: str, corners: int, state_input: str = "tcp_xyz_m", *, legacy: bool = False):
        """Build the selected residual backbone and initialize the analytic prior."""
        super().__init__()
        self.kind = kind
        self.corners = corners
        self.state_input = state_input
        self.legacy = legacy
        state_sizes = {"tcp_xyz_m": 3, "q_rad": 7}
        if state_input not in state_sizes:
            raise ValueError(f"Unknown PINN state input: {state_input}")
        self.state_scale = torch.pi if state_input == "q_rad" else (1.0 if legacy else 0.25)
        input_size = 3 * corners + state_sizes[state_input] + 1 + (6 if legacy else 0)
        output_size = (2 if legacy else 12) * corners
        if kind == "mlp" and legacy:
            self.network = nn.Sequential(
                nn.Linear(input_size, WIDTH),
                nn.Tanh(),
                nn.Linear(WIDTH, WIDTH),
                nn.Tanh(),
                nn.Linear(WIDTH, output_size),
            )
            output = self.network[-1]
        elif kind == "mlp":
            self.network = ResidualMLP(input_size, output_size)
            output = self.network.output
        elif kind == "pinnsformer":
            self.network = TemporalNet(input_size, output_size)
            output = self.network.output
        else:
            raise ValueError(f"Unknown PINN backbone: {kind}")
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.register_buffer("speed", torch.tensor(SPEED_SCALE))

    def _residual(self, context: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.kind == "mlp":
            return self.network(torch.cat((context, t / TIME_SCALE), dim=1))
        return self.network(context, t / TIME_SCALE)

    def jacobian_correction(
        self, points: torch.Tensor, depth: torch.Tensor, state: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Predict a bounded, time-dependent correction for all six twist columns."""
        context = torch.cat((points.flatten(1) / 0.25, 0.12 / depth, state / self.state_scale), dim=1)
        residual = self._residual(context, t).reshape(-1, self.corners, 2, 6).tanh()
        translation, rotation = residual.split(3, dim=-1)
        return JACOBIAN_LIMIT * torch.cat((translation / depth[..., None, None], rotation), dim=-1)

    def predict_with_correction(
        self,
        points: torch.Tensor,
        depth: torch.Tensor,
        state: torch.Tensor,
        twist: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Integrate the corrected average flow over the time interval."""
        correction = self.jacobian_correction(points, depth, state, t)
        flow = image_velocity(points, depth, twist) + (correction * twist[:, None, None, :]).sum(dim=-1)
        return points + t.unsqueeze(-1) * flow, correction

    def forward(
        self,
        points: torch.Tensor,
        depth: torch.Tensor,
        state: torch.Tensor,
        twist: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Predict corner coordinates at time t under a constant camera twist."""
        if not self.legacy:
            prediction, _ = self.predict_with_correction(points, depth, state, twist, t)
            return prediction

        context = torch.cat(
            (points.flatten(1), depth / TIME_SCALE, state / self.state_scale, twist / self.speed), dim=1
        )
        residual = self._residual(context, t)
        return (
            points
            + t.unsqueeze(-1) * image_velocity(points, depth, twist)
            + 0.01 * residual.reshape_as(points)
        )

    def camera_jacobian(
        self, points: np.ndarray, depth: np.ndarray, state: np.ndarray, horizon: float
    ) -> np.ndarray:
        """Map the camera twist to the predicted average feature velocity over the horizon."""
        with torch.inference_mode():
            samples = [
                torch.as_tensor(a, dtype=self.speed.dtype, device=self.speed.device).unsqueeze(0)
                for a in (points, depth, state)
            ]
            if not self.legacy:
                h = self.speed.new_full((1, 1), horizon)
                correction = self.jacobian_correction(*samples, h).reshape(-1, 6).cpu().numpy()
                return interaction(points, depth) + correction

            # Version 1 heads predict a displacement, so keep their original finite difference.
            probes = torch.diag(self.speed * 0.1)
            twist = torch.cat((probes, -probes))
            s, z, context = (sample.expand(12, *sample.shape[1:]) for sample in samples)
            h = self.speed.new_full((12, 1), horizon)
            flow = (
                (self(s, z, context, twist, h) - self(s, z, context, twist, torch.zeros_like(h))) / horizon
            ).flatten(1)
            return ((flow[:6] - flow[6:]) / (2 * probes.diag()[:, None])).T.cpu().numpy()


def loss_terms(
    model: ImagePINN, batch: tuple[torch.Tensor, ...], physics_time: torch.Tensor, focal: torch.Tensor
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """Return the four losses and the mean squared two-dimensional pixel error."""
    points, depth, state, v, t, ground_truth, end_depth = batch
    prediction, correction = model.predict_with_correction(points, depth, state, v, t)
    error = (prediction - ground_truth) * focal
    data = 2 * functional.huber_loss(error, torch.zeros_like(error), delta=DATA_HUBER_PX, reduction="none")

    # Fold the collocation points into the batch for a single forward-mode derivative.
    count = physics_time.shape[0]
    s0, z0, tcp, twist = (
        value.repeat((count,) + (1,) * (value.ndim - 1)) for value in (points, depth, state, v)
    )
    z = torch.lerp(z0, end_depth.repeat(count, 1), (physics_time / t).flatten(0, 1))
    query = physics_time.flatten(0, 1)

    def trajectory(time: torch.Tensor) -> torch.Tensor:
        return model(s0, z0, tcp, twist, time)

    s, ds_dt = torch.func.jvp(trajectory, (query,), (torch.ones_like(query),))
    physics = (ds_dt - image_velocity(s, z, twist)) * focal * t.repeat(count, 1).unsqueeze(-1)
    initial = (model(points, depth, state, v, torch.zeros_like(t)) - points) * focal
    prior = correction * (focal[:, None] * model.speed * TIME_SCALE)
    return (
        data.sum(dim=-1).mean(),
        physics.square().sum(dim=-1).mean(),
        initial.square().sum(dim=-1).mean(),
        prior.square().sum(dim=-2).mean(),
    ), error.detach().square().sum(dim=-1).mean()
