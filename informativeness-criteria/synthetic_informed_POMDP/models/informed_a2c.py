#
# Copyright (C) 2026 Daniel Ebi
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
#

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import tqdm


class RecurrentActor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim):
        super().__init__()
        self.rnn = nn.GRU(obs_dim, hidden_dim, batch_first=True)
        self.policy_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, obs_seq, h0=None):
        out, h = self.rnn(obs_seq, h0)
        logits = self.policy_head(out)
        return torch.softmax(logits, dim=-1), h


class RecurrentCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim):
        super().__init__()
        self.rnn = nn.GRU(obs_dim + action_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, h0=None):
        out, h = self.rnn(x, h0)
        v = self.head(out).squeeze(-1)
        return v, out


class AsymmetricRecurrentCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim, latent_dim):
        super().__init__()
        self.rnn = nn.GRU(obs_dim + action_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, 1)
        )

    def forward(self, x, i, h0=None):
        out, h = self.rnn(x, h0)
        combined = torch.cat([out, i], dim=-1)
        v = self.head(combined).squeeze(-1)
        return v, out
