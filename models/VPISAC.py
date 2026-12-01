from __future__ import annotations

import torch
from torch import Tensor
import torch.distributions as dist
import torch.nn.functional as F
from torch.distributions import MultivariateNormal
from torch.func import stack_module_state, functional_call, vmap
from models.continuous_network import VPISACEnsembleQValueModel, SACPolicyModel, VPIDistributionModel, VPIDistributionModel2
from typing import List, Tuple, Dict, Any
from torch.optim import Optimizer, Adam
import numpy as np
from numpy import ndarray
from models.rl_model import RLModel
from models.experience_replay import ExperienceManager
from models.params import VPISACParams
import copy

class VPISAC(RLModel):
    def __init__(self, state_size: List[int], action_size: int, action_range_min: float, action_range_max: float, params: VPISACParams):
        super().__init__(state_size, action_size, params.gamma)
        self.action_range_min: float = action_range_min
        self.action_range_max: float = action_range_max
        self.params: VPISACParams = params

        self.critics: List[VPISACEnsembleQValueModel] = [VPISACEnsembleQValueModel(state_size, action_size).to(self.device) for _ in range(2 * self.params.ensemble_size)]
        self.base_critic: VPISACEnsembleQValueModel = copy.deepcopy(self.critics[0]).to("meta")
        self.critic_params, self.critic_buffers = stack_module_state(self.critics)
        self.critic_ensemble_forward = vmap(self.single_model_forward, in_dims=(0, 0, None, None))

        self.target_critic_params = {name: p.detach().clone() for name, p in self.critic_params.items()}
        self.target_critic_buffers = {name: b.detach().clone() for name, b in self.critic_buffers.items()}

        self.critics_optimizer: Optimizer = Adam(self.critic_params.values(), lr=self.params.q_value_lr)

        self.policy_model: SACPolicyModel = SACPolicyModel(state_size, action_size).to(self.device)
        self.policy_optim: Optimizer = Adam(self.policy_model.parameters(), lr=params.policy_lr)

        if params.weighted_normals:
            self.vpi_dist_model: VPIDistributionModel2 = VPIDistributionModel2(state_size, action_size, params.vpi_output_norms_amount).to(self.device)
        else:
            self.vpi_dist_model: VPIDistributionModel = VPIDistributionModel(state_size, action_size, params.vpi_output_norms_amount).to(self.device)
        
        self.vpi_dist_optim: Optimizer = Adam(self.vpi_dist_model.parameters(), lr=params.vpi_lr)

        self.loss_function: torch.nn.MSELoss = torch.nn.MSELoss()

        self.experience_replay: ExperienceManager = ExperienceManager(params.experience_replay_max_size, params.batch_size, params.experience_replay_min_size,
                                                                      self.state_size, params.experience_replay_state_to_uint8, self.device, action_size=action_size)
        
        self.step_count: int = 0
        self.multi_normal: MultivariateNormal = MultivariateNormal(loc=torch.zeros(self.actions_amount), covariance_matrix=torch.eye(self.actions_amount))
        self.normal: dist.Normal = dist.Normal(loc=0.0, scale=1.0)
        self.vpi_const: float = params.initial_vpi_const

    def single_model_forward(self, params, buffers, states, actions):
        return functional_call(self.base_critic, (params, buffers), (states, actions))
    
    def get_next_action(self, state: Tensor) -> ndarray:
        if self.step_count < self.params.uniform_start_steps:
            return np.random.uniform(low=self.action_range_min, high=self.action_range_max, size=(self.actions_amount))

        with torch.no_grad():
            state = state.to(self.device)
            mu: Tensor
            sigma: Tensor
            mu, sigma = self.policy_model(state)

            mu = mu.cpu()
            sigma = sigma.cpu()
            action: Tensor = torch.sigmoid(mu + sigma * self.multi_normal.sample())
            action = action * (self.action_range_max - self.action_range_min) + self.action_range_min
            return action.numpy()
    
    def inference_next_action(self, state: Tensor) -> ndarray:
        with torch.no_grad():
            state = state.to(self.device)
            action = self._get_state_best_action(state)
            return action.cpu().numpy()
    
    def _get_state_best_action(self, state: Tensor) -> Tensor:
        return self._get_state_best_action_1(state)
    
    def _get_state_best_action_1(self, state: Tensor) -> Tensor:
        mu: Tensor
        mu, _ = self.policy_model(state)
        action: Tensor = torch.sigmoid(mu)
        action = action * (self.action_range_max - self.action_range_min) + self.action_range_min
        return action

    def _normal_prob(self, tensor: Tensor, loc: Tensor, scale: Tensor, delta: float = 1e-5) -> Tensor:
        exponent: Tensor = -0.5 * ((tensor - loc) / (scale + delta))**2
        frac: Tensor = 1.0 / (scale * np.sqrt(2 * np.pi) + delta)
        return frac * exponent.exp()

    def _sample_from_ensemble(self, state: Tensor, action: Tensor) -> Tuple[Tensor, Tensor]:
        mus: Tensor # [2 * ensemble_size x batch_size x 1]
        log_sigmas: Tensor # [2 * ensemble_size x batch_size x 1]
        mus, log_sigmas = self.critic_ensemble_forward(self.critic_params, self.critic_buffers, state, action)
        mu_tensor: Tensor = torch.cat(mus.chunk(2, dim=0), dim=-1) # [ensemble_size x batch_size x 2]
        log_sigma_tensor: Tensor = torch.cat(log_sigmas.chunk(2, dim=0), dim=-1) # [ensemble_size x batch_size x 2]

        return mu_tensor, log_sigma_tensor

    def _sample_from_target_ensemble(self, state: Tensor, action: Tensor) -> Tuple[Tensor, Tensor]:
        mus: Tensor # [2 * ensemble_size x batch_size x 1]
        log_sigmas: Tensor # [2 * ensemble_size x batch_size x 1]
        mus, log_sigmas = self.critic_ensemble_forward(self.target_critic_params, self.target_critic_buffers, state, action)
        mu_tensor: Tensor = torch.cat(mus.chunk(2, dim=0), dim=-1) # [ensemble_size x batch_size x 2]
        log_sigma_tensor: Tensor = torch.cat(log_sigmas.chunk(2, dim=0), dim=-1) # [ensemble_size x batch_size x 2]
        
        return mu_tensor, log_sigma_tensor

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
        sample: Tensor = self.normal.sample(matrix_mu.size()).to(self.device) # [batch_size x action_dim]
        norm_action: Tensor = matrix_mu + matrix_sigma * sample # [batch_size x action_dim]
        action = torch.sigmoid(norm_action) * (self.action_range_max - self.action_range_min) + self.action_range_min # [batch_size x action_dim]

        return norm_action, action

    def _get_vpi_dist_action_from_state(self, state: Tensor) -> Tuple[Tensor, Tensor]:
        mu_stack, sigma_stack, weights = self._get_vpi_dist_params(state)
        return self._get_vpi_dist_action_from_params(mu_stack, sigma_stack, weights)
    
    def _policy_action_and_log_prob(self, state: Tensor, delta: float = 1e-5) -> Tuple[Tensor, Tensor, Tensor]:
        # Policy action
        mu: Tensor # [batch_size x action_dim]
        sigma: Tensor # [batch_size x action_dim]
        mu, sigma = self.policy_model(state)

        sample: Tensor = self.multi_normal.sample([self.params.batch_size]).to(self.device) # [batch_size x action_dim]
        norm_action: Tensor = mu + sigma * sample # [batch_size x action_dim]
        action = torch.sigmoid(norm_action) * (self.action_range_max - self.action_range_min) + self.action_range_min # [batch_size x action_dim]

        # Policy log prob
        u: Tensor = norm_action
        derivative: Tensor = (self.action_range_max - self.action_range_min) / ((action - self.action_range_min) * (self.action_range_max - action) + delta)
        policy_log_prob: Tensor = torch.log(self._normal_prob(u, mu, sigma) + delta) + torch.log(derivative) # [batch_size x action_dim]
        policy_log_prob = policy_log_prob.sum(dim=-1, keepdim=True) # [batch_size x 1]

        # VPI distribution log prob
        all_mu: Tensor # [batch_size x action_dim * output_norms_amount]
        all_sigma: Tensor # [batch_size x action_dim * output_norms_amount]
        vpi_weights: Tensor # [batch_size x output_norms_amount]
        all_mu, all_sigma, vpi_weights = self.vpi_dist_model(state)
        mu_stack: Tensor = torch.stack(torch.chunk(all_mu, self.params.vpi_output_norms_amount, dim=-1)) # [norm_amount x batch_size x action_dim]
        sigma_stack: Tensor = torch.stack(torch.chunk(all_sigma, self.params.vpi_output_norms_amount, dim=-1)) # [norm_amount x batch_size x action_dim]

        u_copies: Tensor = u.unsqueeze(0).expand(self.params.vpi_output_norms_amount, -1, -1) # [norm_amount x batch_size x action_dim]
        vpi_probs: Tensor = (self._normal_prob(u_copies, mu_stack, sigma_stack) + delta) * derivative # [norm_amount x batch_size x action_dim]
        vpi_probs = torch.log(vpi_probs + delta).sum(dim=-1, keepdim=True) # [vpi_norm_amount x batch_size x 1]
        vpi_log_weights: Tensor = torch.log(vpi_weights.T.unsqueeze(-1) + delta) # [vpi_norm_amount x batch_size x 1]
        vpi_dist_log_prob = torch.logsumexp(vpi_probs + vpi_log_weights, dim=0) # [batch_size x 1]

        return action, policy_log_prob, vpi_dist_log_prob
        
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
            mus: Tensor
            mus, _ = self._sample_from_ensemble(state, optimal_action) # [ensemble_size x batch_size x 2]
            min_mus: Tensor = torch.min(mus, dim=-1, keepdim=True)[0] # [ensemble_size x batch_size x 1]
            optimal_action_value = torch.mean(min_mus, dim=0) # [batch_size x 1]

        q_mus: Tensor # [ensemble_size x batch_size x 2]
        q_mus, _ = self._sample_from_ensemble(state, action)
        q_min_mus: Tensor = torch.min(q_mus, dim=-1, keepdim=True)[0] # [ensemble_size x batch_size x 1]
        q_mu: Tensor = torch.mean(q_min_mus, dim=0) # [batch_size x 1]
        q_sigma_epistemic: Tensor = torch.std(q_min_mus, dim=0, correction=0) # [batch_size x 1]

        z: Tensor = (optimal_action_value - q_mu) / (q_sigma_epistemic + delta) # [batch_size x 1]
        pdf: Tensor = self._normal_prob(z, 0.0, 1.0) # [batch_size x 1]
        cdf: Tensor = self.normal.cdf(z) # [batch_size x 1]
        vpi: Tensor = q_sigma_epistemic * pdf + (q_mu - optimal_action_value) * (1.0 - cdf) # [batch_size x 1]
        vpi = torch.clamp(vpi, min=0.0)
        vpi_log: Tensor = torch.log(vpi + delta) # [batch_size x 1]

        return (vpi_dist_log_prob - vpi_log).mean()


    def improve(self, state: Tensor, action: int | Tensor, reward: float, next_state: Tensor, terminated: bool, truncated: bool, env_id: int = 0) -> None:
        self.experience_replay.add_experience(state, action, reward, next_state, terminated)
        self.step_count += 1
        if self.vpi_const > self.params.min_vpi_const:
            prop: float = self.step_count / self.params.total_steps_of_vpi_const_decay
            self.vpi_const = prop * self.params.min_vpi_const + (1.0 - prop) * self.params.initial_vpi_const
        if self.experience_replay.can_get_batch() and (self.step_count % self.params.steps_per_update == 0):
            self.update_models()
    
    def update_models(self) -> None:
        for t in range(self.params.repeats_per_update):
            # Get batch of experiences
            experience_tensors: Tuple[Tensor, Tensor, Tensor, Tensor, Tensor] = self.experience_replay.get_batch(discrete_action=False)
            
            state_tensor: Tensor = experience_tensors[0]
            action_tensor: Tensor = experience_tensors[1]
            reward_tensor: Tensor = experience_tensors[2]
            next_state_tensor: Tensor = experience_tensors[3]
            episode_terminated_tensor: Tensor = experience_tensors[4]

            # Compute the temporal difference target
            with torch.no_grad():
                pred_next_actions: Tensor # [batch_size x action_dim]
                pred_next_actions_log_probs: Tensor # [batch_size x 1]
                vpi_dist_log_prob: Tensor # [batch_size x 1]
                pred_next_actions, pred_next_actions_log_probs, vpi_dist_log_prob = self._policy_action_and_log_prob(next_state_tensor)

                pred_next_q_values: Tensor # [ensemble_size x batch_size x 2]
                pred_next_q_values, _ = self._sample_from_target_ensemble(next_state_tensor, pred_next_actions)
                pred_next_min_q_values: Tensor = torch.min(pred_next_q_values, dim=-1, keepdim=True)[0] # [ensemble_size x batch_size x 1]
                temp = pred_next_min_q_values - self.vpi_const * pred_next_actions_log_probs # [ensemble_size x batch_size x 1]
                temp = temp + self.vpi_const * vpi_dist_log_prob # [ensemble_size x batch_size x 1]
                td_target: Tensor = reward_tensor + self.params.gamma * (1 - episode_terminated_tensor) * temp # [ensemble_size x batch_size x 1]

            # Update critic ensemble
            self.critics_optimizer.zero_grad()
            mus: Tensor # [ensemble_size x batch_size x 2]
            log_sigmas: Tensor # [ensemble_size x batch_size x 2]
            mus, log_sigmas = self._sample_from_ensemble(state_tensor, action_tensor)
            vars = torch.exp(2 * log_sigmas) # [ensemble_size x batch_size x 2]
            critics_loss: Tensor = F.gaussian_nll_loss(mus, td_target.expand_as(mus), vars)
            critics_loss.backward()
            self.critics_optimizer.step()

            # Update policy model parameters
            predicted_actions: Tensor
            predicted_actions_log_probs: Tensor
            predicted_actions, predicted_actions_log_probs, predicted_actions_vpi_dist_log_prob = self._policy_action_and_log_prob(state_tensor)
            q_vals: Tensor # [ensemble_size x batch_size x 2]
            q_vals, _ = self._sample_from_ensemble(state_tensor, predicted_actions)
            min_q_vals: Tensor = torch.min(q_vals, dim=-1, keepdim=True)[0] # [ensemble_size x batch_size x 1]
            policy_loss: Tensor = -torch.mean(min_q_vals, dim=0) # [batch_size x 1]
            policy_loss = policy_loss + self.vpi_const * predicted_actions_log_probs
            policy_loss = policy_loss - self.vpi_const * predicted_actions_vpi_dist_log_prob
            policy_loss = policy_loss.mean()
            self.policy_optim.zero_grad()
            policy_loss.backward()
            self.policy_optim.step()

            # Update VPI distribution model parameters
            vpi_dist_loss: Tensor = self._get_vpi_dist_model_loss(next_state_tensor)
            self.vpi_dist_optim.zero_grad()
            vpi_dist_loss.backward()
            self.vpi_dist_optim.step()

            # Polyak update target models
            with torch.no_grad():
                for name in self.critic_params:
                    self.target_critic_params[name].lerp_(self.critic_params[name], 1.0 - self.params.polyak)

    
    def get_params_dict(self) -> Dict[str, Any]:
        return self.params.to_dict()
    
    def new(self) -> RLModel:
        return VPISAC(self.state_size, self.actions_amount, self.action_range_min, self.action_range_max, self.params)
    
    def save(self) -> None:
        torch.save(self.policy_model.state_dict(), "./saved_models/vpisac_policy.pth")
        torch.save(self.vpi_dist_model.state_dict(), "./saved_models/vpisac_vpi.pth")
    
    def load(self, path: str) -> None:
        pass