import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, Any

class PhysicsLayer(nn.Module):
    """
    Physical vehicle dynamics and battery balance layer.
    Default vehicle parameters match the trained 42.2 kWh BMW i3.
    """
    def __init__(self):
        super(PhysicsLayer, self).__init__()
        self.register_buffer('battery_capacity', torch.tensor(42.2))         # kWh
        self.register_buffer('vehicle_mass', torch.tensor(1300.0))           # kg
        self.register_buffer('drag_coeff', torch.tensor(0.29))               # Cd
        self.register_buffer('frontal_area', torch.tensor(2.38))             # m^2
        self.register_buffer('air_density', torch.tensor(1.225))             # kg/m^3
        self.register_buffer('rolling_resistance', torch.tensor(0.01))        # Crr
        self.register_buffer('gravity', torch.tensor(9.81))                  # m/s^2
        self.register_buffer('drivetrain_efficiency', torch.tensor(0.85))    # eta_drive
        self.register_buffer('regen_efficiency', torch.tensor(0.70))         # eta_regen
        self.register_buffer('aux_power', torch.tensor(1.5))                 # kW baseline aux
        self.register_buffer('temp_ref', torch.tensor(25.0))                 # deg C
        self.register_buffer('temp_coeff', torch.tensor(0.005))              # 1/deg C
        self.register_buffer('min_energy_per_km', torch.tensor(0.15))        # kWh/km
        self.register_buffer('max_energy_per_km', torch.tensor(0.50))        # kWh/km

    def calculate_driving_forces(
        self,
        velocity_kmh: torch.Tensor,
        acceleration_ms2: torch.Tensor,
        elevation_grade: torch.Tensor,
        mass: Optional[float] = None,
        drag_coeff: Optional[float] = None,
        frontal_area: Optional[float] = None,
        rolling_resistance: Optional[float] = None
    ) -> Dict[str, torch.Tensor]:
        m = mass if mass is not None else float(self.vehicle_mass.item())
        cd = drag_coeff if drag_coeff is not None else float(self.drag_coeff.item())
        fa = frontal_area if frontal_area is not None else float(self.frontal_area.item())
        crr = rolling_resistance if rolling_resistance is not None else float(self.rolling_resistance.item())

        velocity_ms = torch.clamp(velocity_kmh / 3.6, min=0.0)
        drag_force = 0.5 * float(self.air_density.item()) * cd * fa * (velocity_ms ** 2)
        rolling_force = crr * m * float(self.gravity.item()) * torch.where(velocity_ms > 0.05, 1.0, 0.0)
        grade_rad = torch.atan(torch.clamp(elevation_grade / 100.0, min=-0.3, max=0.3))
        gravity_force = m * float(self.gravity.item()) * torch.sin(grade_rad)
        accel_force = m * torch.clamp(acceleration_ms2, min=-6.0, max=5.0)

        total_force = drag_force + rolling_force + gravity_force + accel_force
        return {
            'drag_force': drag_force,
            'rolling_force': rolling_force,
            'gravity_force': gravity_force,
            'accel_force': accel_force,
            'total_force': total_force,
            'velocity_ms': velocity_ms
        }

    def calculate_theoretical_power(
        self,
        velocity_kmh: torch.Tensor,
        acceleration_ms2: torch.Tensor,
        elevation_grade: torch.Tensor,
        ambient_temp: torch.Tensor,
        ac_on: bool = False,
        vehicle: Optional[Any] = None
    ) -> torch.Tensor:
        mass = getattr(vehicle, 'mass_kg', None)
        drag_coeff = getattr(vehicle, 'drag_coefficient', None)
        frontal_area = getattr(vehicle, 'frontal_area_m2', None)
        rolling_resistance = getattr(vehicle, 'rolling_resistance', None)
        drivetrain_efficiency = getattr(vehicle, 'drivetrain_efficiency', float(self.drivetrain_efficiency.item()))
        regen_efficiency = getattr(vehicle, 'regen_efficiency', float(self.regen_efficiency.item()))
        aux_power = getattr(vehicle, 'aux_power_kw', float(self.aux_power.item()))

        forces = self.calculate_driving_forces(
            velocity_kmh, acceleration_ms2, elevation_grade,
            mass=mass, drag_coeff=drag_coeff, frontal_area=frontal_area, rolling_resistance=rolling_resistance
        )
        wheel_power = forces['total_force'] * forces['velocity_ms'] / 1000.0  # kW

        temp_factor = 1.0 - float(self.temp_coeff.item()) * torch.abs(ambient_temp - float(self.temp_ref.item()))
        adjusted_efficiency = drivetrain_efficiency * torch.clamp(temp_factor, min=0.70, max=1.0)

        motor_power = torch.where(
            wheel_power >= 0,
            wheel_power / adjusted_efficiency,
            wheel_power * regen_efficiency
        )
        # Cap regenerative braking to physically realistic limits (-60 kW)
        motor_power = torch.clamp(motor_power, min=-60.0, max=150.0)

        aux = aux_power + (1.5 if ac_on else 0.0)
        total_power = motor_power + aux
        return total_power

    def forward(self, predictions: Dict[str, torch.Tensor], inputs: torch.Tensor) -> Dict[str, torch.Tensor]:
        velocity = torch.clamp(inputs[:, -1, 0], min=0.1)
        elevation = inputs[:, -1, 1]
        acceleration = inputs[:, -1, 4]
        ambient_temp = inputs[:, -1, 3]

        physics_power = self.calculate_theoretical_power(velocity, acceleration, elevation, ambient_temp)
        predicted_power = predictions['power'].squeeze(-1)
        power_loss = F.huber_loss(predicted_power, physics_power, delta=5.0)

        soc_pred = predictions['soc'].squeeze(-1)
        soc_bound_loss = torch.mean(F.relu(soc_pred - 1.0) + F.relu(-soc_pred))
        power_magnitude_loss = torch.mean(F.relu(torch.abs(predicted_power) - 80.0))

        return {
            'power_physics': power_loss,
            'soc_constraint': soc_bound_loss,
            'power_magnitude': power_magnitude_loss,
            'total_physics': power_loss + 0.5 * soc_bound_loss + 0.1 * power_magnitude_loss
        }

class AttentionLayer(nn.Module):
    def __init__(self, hidden_size: int = 256):
        super(AttentionLayer, self).__init__()
        self.hidden_size = hidden_size
        self.attention = nn.Linear(hidden_size, 1)

    def forward(self, lstm_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # lstm_output: [batch_size, seq_len, hidden_size]
        raw_scores = self.attention(lstm_output) # [batch_size, seq_len, 1]
        weights = torch.softmax(raw_scores, dim=1) # [batch_size, seq_len, 1]
        attended_output = torch.sum(weights * lstm_output, dim=1) # [batch_size, hidden_size]
        return attended_output, weights

class EVRangePINN(nn.Module):
    def __init__(self, input_size: int = 16, hidden_size: int = 256, num_layers: int = 3, dropout: float = 0.3, physics_weight: float = 0.5):
        super(EVRangePINN, self).__init__()
        self.physics_weight = physics_weight
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.input_projection = nn.Linear(input_size, hidden_size)

        self.lstm = nn.LSTM(
            hidden_size, hidden_size, num_layers,
            dropout=dropout, batch_first=True, bidirectional=False
        )

        self.attention = AttentionLayer(hidden_size)
        self.physics_layer = PhysicsLayer()

        self.feature_extractor = nn.ModuleDict({
            'soc_features': nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.LayerNorm(hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout)
            ),
            'power_features': nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.LayerNorm(hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
        })

        self.soc_predictor = nn.Sequential(
            nn.Linear(hidden_size // 2, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        self.power_predictor = nn.Sequential(
            nn.Linear(hidden_size // 2, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        self.range_estimator = nn.Sequential(
            nn.Linear(hidden_size + 2, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.ReLU()
        )

    def calculate_range(self, soc_pred: torch.Tensor, power_pred: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        remaining_energy = soc_pred * self.physics_layer.battery_capacity
        power_consumption = torch.clamp(torch.abs(power_pred), min=1.0, max=80.0)
        velocity_safe = torch.clamp(velocity, min=1.0)
        energy_rate = torch.clamp(power_consumption / velocity_safe, min=0.10, max=0.60)
        range_pred = torch.clamp(remaining_energy / energy_rate, min=0.0, max=800.0)
        return range_pred

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Clean forward pass matching export_to_onnx.py and physical velocity.
        x: [batch_size, seq_len, 16]
        """
        x_proj = self.input_projection(x)
        lstm_out, _ = self.lstm(x_proj)
        attended_features, weights = self.attention(lstm_out)

        soc_features = self.feature_extractor['soc_features'](attended_features)
        power_features = self.feature_extractor['power_features'](attended_features)

        soc_pred = self.soc_predictor(soc_features)
        power_raw = self.power_predictor(power_features)
        power_pred = torch.tanh(power_raw) * 50.0

        velocity = x[:, -1, 0] # physical velocity in km/h
        range_pred = self.calculate_range(soc_pred.squeeze(-1), power_pred.squeeze(-1), velocity)

        range_features = torch.cat([attended_features, soc_pred, power_pred], dim=1)
        range_nn = self.range_estimator(range_features)

        final_range = 0.7 * range_pred.unsqueeze(1) + 0.3 * range_nn

        return {
            'soc': soc_pred,
            'power': power_pred,
            'range': final_range,
            'attention_weights': weights
        }

    def original_forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Original forward pass matching pinns_model_new.ipynb (for parity testing).
        x: [batch_size, seq_len, 16]
        """
        x_proj = self.input_projection(x)
        lstm_out, _ = self.lstm(x_proj)
        attended_features, weights = self.attention(lstm_out)

        soc_features = self.feature_extractor['soc_features'](attended_features)
        power_features = self.feature_extractor['power_features'](attended_features)

        soc_pred = self.soc_predictor(soc_features)
        power_raw = self.power_predictor(power_features)
        power_pred = torch.tanh(power_raw) * 50.0

        # Bug in original notebook: velocity came from projected embeddings x_proj[:, -1, 0]
        velocity_bug = x_proj[:, -1, 0]
        range_pred = self.calculate_range(soc_pred.squeeze(-1), power_pred.squeeze(-1), velocity_bug)

        range_features = torch.cat([attended_features, soc_pred, power_pred], dim=1)
        range_nn = self.range_estimator(range_features)

        final_range = 0.7 * range_pred.unsqueeze(1) + 0.3 * range_nn

        return {
            'soc': soc_pred,
            'power': power_pred,
            'range': final_range,
            'attention_weights': weights
        }
