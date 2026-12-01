from __future__ import annotations

import torch
from torch import Tensor
import torch.distributions as dist
from models.continuous_network import ContinuousQValueModel, ContinuousPolicyModel, VPIDistributionModel2, VPISACQValueModel
from typing import List, Tuple, Dict, Any
from torch.optim import Optimizer, Adam
import numpy as np
from numpy import ndarray
from models.rl_model import RLModel
from models.experience_replay import ExperienceManagerInterface, ExperienceManager
from models.params import VPITD3Params
import copy

class VPITD3(RLModel):
    def __init__(self, state_size: List[int], action_size: int, action_range_min: float, action_range_max: float, params: VPITD3Params):
        super().__init__(state_size, action_size, params.gamma)
        self.action_range_min: float = action_range_min
        self.action_range_max: float = action_range_max
        self.params: VPITD3Params = params

        self.q_value_model1: VPISACQValueModel = VPISACQValueModel(state_size, action_size).to(self.device)
        self.target_q_value_model1: VPISACQValueModel = copy.deepcopy(self.q_value_model1)
        self.q_value_optim1: Optimizer = Adam(self.q_value_model1.parameters(), lr=params.q_value_lr)

        self.q_value_model2: VPISACQValueModel = VPISACQValueModel(state_size, action_size).to(self.device)
        self.target_q_value_model2: VPISACQValueModel = copy.deepcopy(self.q_value_model2)
        self.q_value_optim2: Optimizer = Adam(self.q_value_model2.parameters(), lr=params.q_value_lr)

        self.policy_model: ContinuousPolicyModel = ContinuousPolicyModel(state_size, action_size).to(self.device)
        self.target_policy_model: ContinuousPolicyModel = copy.deepcopy(self.policy_model)
        self.policy_optim: Optimizer = Adam(self.policy_model.parameters(), lr=params.policy_lr)

        self.vpi_dist_model: VPIDistributionModel2 = VPIDistributionModel2(state_size, action_size, 1).to(self.device)
        self.vpi_optim: Optimizer = Adam(self.vpi_dist_model.parameters(), lr=self.params.vpi_lr)

        self.loss_function: torch.nn.MSELoss = torch.nn.MSELoss()

        self.experience_replay: ExperienceManager = ExperienceManager(params.experience_replay_max_size, params.batch_size, self.state_size,
                                                                      params.experience_replay_state_to_uint8, self.device, action_size=action_size)
        
        self.eps: float = params.initial_eps
        self.step_count: int = 0
        self.norm: dist.Normal = dist.Normal(loc=0.0, scale=1.0)
    
    def get_next_action(self, state: Tensor) -> ndarray:
        if self.step_count < self.params.uniform_start_steps:
            return np.random.uniform(low=self.action_range_min, high=self.action_range_max, size=(self.actions_amount))

        with torch.no_grad():
            state = state.to(self.device)
            rand: float = np.random.uniform(0.0, 1.0)
            if rand > self.params.vpi_explore_eps:
                norm: dist.Normal = dist.Normal(loc=0.0, scale=self.eps)
                action: Tensor = self.policy_model(state) * (self.action_range_max - self.action_range_min) + self.action_range_min
                action = action.cpu()
                noise: Tensor = norm.sample([self.actions_amount])
                return torch.clamp(action + noise, min=self.action_range_min, max=self.action_range_max).numpy()

            mu: Tensor
            sigma: Tensor
            mu, sigma, _ = self.vpi_dist_model(state)
            mu = mu.cpu()
            sigma = sigma.cpu()
            norm_action: Tensor = mu + sigma * self.norm.sample([self.actions_amount])
            action: Tensor = torch.sigmoid(norm_action) * (self.action_range_max - self.action_range_min) + self.action_range_min
            return action.cpu().numpy()

    def inference_next_action(self, state: Tensor) -> ndarray:
        with torch.no_grad():
            state = state.to(self.device)
            action: Tensor = self.policy_model(state) * (self.action_range_max - self.action_range_min) + self.action_range_min
            return action.cpu().numpy()

    def _get_state_best_action(self, state: Tensor) -> Tensor:
        return self.policy_model(state) * (self.action_range_max - self.action_range_min) + self.action_range_min

    def _normal_prob(self, tensor: Tensor, loc: Tensor, scale: Tensor) -> Tensor:
        exponent: Tensor = -0.5 * ((tensor - loc) / scale)**2
        frac: Tensor = 1.0 / (scale * np.sqrt(2 * np.pi))
        return frac * exponent.exp()

    def _get_vpi_dist_params(self, state: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        all_mu: Tensor # [batch_size x action_dim * output_norms_amount]
        all_sigma: Tensor # [batch_size x action_dim * output_norms_amount]
        weights: Tensor # [batch_size x output_norms_amount]
        all_mu, all_sigma, weights = self.vpi_dist_model(state)
        mu_stack: Tensor = torch.stack(torch.chunk(all_mu, self.params.vpi_output_norms_amount, dim=-1)) # [norm_amount x batch_size x action_dim]
        sigma_stack: Tensor = torch.stack(torch.chunk(all_sigma, self.params.vpi_output_norms_amount, dim=-1)) # [norm_amount x batch_size x action_dim]

        return mu_stack, sigma_stack, weights

    def _get_vpi_dist_action_from_params(self, mu_stack: Tensor, sigma_stack: Tensor, weights: Tensor) -> Tuple[Tensor, Tensor]:
        rand: Tensor = torch.multinomial(weights, num_samples=1).squeeze(dim=-1)
        matrix_mu: Tensor = mu_stack[rand].diagonal(dim1=0, dim2=1).T # [batch_size x action_dim]
        matrix_sigma: Tensor = sigma_stack[rand].diagonal(dim1=0, dim2=1).T # [batch_size x action_dim]
        sample: Tensor = self.norm.sample(matrix_mu.size()).to(self.device) # [batch_size x action_dim]
        norm_action: Tensor = matrix_mu + matrix_sigma * sample # [batch_size x action_dim]
        action = torch.sigmoid(norm_action) * (self.action_range_max - self.action_range_min) + self.action_range_min # [batch_size x action_dim]

        return norm_action, action

    def _get_vpi_dist_model_loss(self, state: Tensor, delta: float = 1e-5) -> Tensor:
        mu_stack: Tensor # [norm_amount x batch_size x action_dim]
        sigma_stack: Tensor # [norm_amount x batch_size x action_dim]
        weights: Tensor # [batch_size x output_norms_amount]
        norm_action: Tensor # [batch_size x action_dim]
        action: Tensor # [batch_size x action_dim]
        mu_stack, sigma_stack, weights = self._get_vpi_dist_params(state)
        norm_action, action = self._get_vpi_dist_action_from_params(mu_stack, sigma_stack, weights)
                
        # Get vpi distribution log probs
        u: Tensor = norm_action # [batch_size x action_dim]
        derivative: Tensor = (self.action_range_max - self.action_range_min) / ((action - self.action_range_min) * (self.action_range_max - action) + delta)
        u_copies: Tensor = u.unsqueeze(0).expand(self.params.vpi_output_norms_amount, -1, -1) # [norm_amount x batch_size x action_dim]
        probs: Tensor = (self._normal_prob(u_copies, mu_stack, sigma_stack) + delta) * derivative # [norm_amount x batch_size x action_dim]
        probs = torch.log(probs + delta).sum(dim=-1, keepdim=True) # [norm_amount x batch_size x 1]
        weights_log: Tensor = torch.log(weights.T.unsqueeze(-1) + delta) # [norm_amount x batch_size x 1]
        vpi_dist_log_prob: Tensor = torch.logsumexp(probs + weights_log, dim=0) # [batch_size x 1]

        # Compute log of VPI
        optimal_action_value: Tensor # [batch_size x 1]
        with torch.no_grad():
            optimal_action: Tensor = self._get_state_best_action(state) # [batch_size x action_dim]
            q1, _ = self.q_value_model1(state, optimal_action)
            q2, _ = self.q_value_model2(state, optimal_action)
            optimal_action_value = torch.min(q1, q2) # [batch_size x 1]
        
        mu1, sigma1 = self.q_value_model1(state, action)
        mu2, sigma2 = self.q_value_model2(state, action)
        q_mu: Tensor = torch.min(mu1, mu2) # [batch_size x 1]
        q_sigma: Tensor =  torch.where(mu1 < mu2, sigma1, sigma2) # [batch_size x 1]

        z: Tensor = (optimal_action_value - q_mu) / (q_sigma + delta) # [batch_size x 1]
        pdf: Tensor = self._normal_prob(z, 0.0, 1.0) # [batch_size x 1]
        cdf: Tensor = self.norm.cdf(z) # [batch_size x 1]
        vpi: Tensor = q_sigma * pdf + (q_mu - optimal_action_value) * (1.0 - cdf) # [batch_size x 1]
        vpi_log: Tensor = torch.log(vpi + delta) # [batch_size x 1]

        return (vpi_dist_log_prob - vpi_log).mean()

    def _sample_q_value(self, model: VPISACQValueModel, state: Tensor, action: Tensor) -> Tensor:
        mu: Tensor
        sigma: Tensor
        mu, sigma = model(state, action)
        return mu + sigma * self.norm.sample(sigma.size()).to(self.device)

    def improve(self, state: Tensor, action: int | Tensor, reward: float, next_state: Tensor, terminated: bool, truncated: bool, env_id: int = 0) -> None:
        self.experience_replay.add_experience(state, action, reward, next_state, terminated)
        self.step_count += 1
        if self.eps > self.params.min_eps:
            proportion: float = self.step_count / self.params.total_steps_of_eps_decay
            self.eps = proportion * self.params.min_eps + (1.0 - proportion) * self.params.initial_eps
        if self.experience_replay.can_get_batch() and (self.step_count % self.params.steps_per_update == 0):
            self.update_models()
    
    def update_models(self) -> None:
        for repeat in range(self.params.repeats_per_update):
            experience_tensors: Tuple[Tensor, Tensor, Tensor, Tensor, Tensor] = self.experience_replay.get_batch(discrete_action=False)
            
            state_tensor: Tensor = experience_tensors[0]
            action_tensor: Tensor = experience_tensors[1]
            reward_tensor: Tensor = experience_tensors[2]
            next_state_tensor: Tensor = experience_tensors[3]
            episode_terminated_tensor: Tensor = experience_tensors[4]

            with torch.no_grad():
                pred_next_actions: Tensor = self.target_policy_model(next_state_tensor) # [batch_size x action_dim]
                norm: dist.Normal = dist.Normal(loc=0.0, scale=self.params.target_noise_std)
                noise: Tensor = norm.sample([self.params.batch_size, self.actions_amount]) # [batch_size x action_dim]
                noise = torch.clamp(noise, min=-self.params.noise_clip, max=self.params.noise_clip).to(self.device)
                pred_next_actions = torch.clamp(pred_next_actions + noise, min=self.action_range_min, max=self.action_range_max)

                pred_next_q_value1, _ = self.target_q_value_model1(next_state_tensor, pred_next_actions)
                pred_next_q_value2, _ = self.target_q_value_model2(next_state_tensor, pred_next_actions)
                td_target: Tensor = reward_tensor + self.params.gamma * (1 - episode_terminated_tensor) * torch.min(pred_next_q_value1, pred_next_q_value2)
            
            predicted_q_value1: Tensor = self._sample_q_value(self.q_value_model1, state_tensor, action_tensor)
            q_model_loss1: Tensor = self.loss_function(predicted_q_value1, td_target)
            self.q_value_optim1.zero_grad()
            q_model_loss1.backward()
            self.q_value_optim1.step()

            predicted_q_value2: Tensor = self._sample_q_value(self.q_value_model2, state_tensor, action_tensor)
            q_model_loss2: Tensor = self.loss_function(predicted_q_value2, td_target)
            self.q_value_optim2.zero_grad()
            q_model_loss2.backward()
            self.q_value_optim2.step()

            vpi_dist_loss: Tensor = self._get_vpi_dist_model_loss(next_state_tensor)
            self.vpi_optim.zero_grad()
            vpi_dist_loss.backward()
            self.vpi_optim.step()

            if repeat % self.params.policy_delay == 0:
                predicted_actions: Tensor = self.policy_model(state_tensor)
                q_value, _ = self.q_value_model1(state_tensor, predicted_actions)
                policy_loss: Tensor = -q_value
                policy_loss = policy_loss.mean()
                self.policy_optim.zero_grad()
                policy_loss.backward()
                self.policy_optim.step()

                self.target_q_value_model1.polyak_update(self.q_value_model1, self.params.polyak)
                self.target_q_value_model2.polyak_update(self.q_value_model2, self.params.polyak)
                self.target_policy_model.polyak_update(self.policy_model, self.params.polyak)

    
    def get_params_dict(self) -> Dict[str, Any]:
        return self.params.to_dict()
    
    def new(self) -> RLModel:
        return VPITD3(self.state_size, self.actions_amount, self.action_range_min, self.action_range_max, self.params)
    
    def save(self) -> None:
        torch.save(self.q_value_model1.state_dict(), "./saved_models/vpitd3_q1.pth")
        torch.save(self.q_value_model2.state_dict(), "./saved_models/vpitd3_q2.pth")
        torch.save(self.policy_model.state_dict(), "./saved_models/vpitd3_policy.pth")
    
    def load(self, path: str) -> None:
        pass