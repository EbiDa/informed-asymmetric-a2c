# Informed Asymmetric Actor-Critic (`informed-asymmetric-a2c`)
This repository contains the code and data of the paper
> Ebi, Lambrechts, Ernst, Böhm. "Informed Asymmetric Actor-Critic: Leveraging Privileged Signals Beyond Full-State Access".

A preprint is available on [arXiv](https://arxiv.org/abs/2509.26000).

## Abstract
Asymmetric actor-critic methods are widely used in partially observable reinforcement learning, but typically assume full state
observability to condition the critic during training, which is often unrealistic in practice. We introduce the informed
asymmetric actor-critic framework, allowing the critic to be conditioned on arbitrary state-dependent privileged signals without
requiring access to the full state. We show that any such privileged signal yields unbiased policy gradient estimates,
substantially expanding the set of admissible privileged information. This raises the problem of selecting the most adequate
privileged information in order to improve learning. For this purpose, we propose two novel informativeness criteria: a
dependence-based test that can be applied prior to training, and a criterion based on improvements in value prediction accuracy
that can be applied post-hoc. Empirical results on partially observable benchmark tasks and synthetic environments demonstrate
that carefully selected privileged signals can match or outperform full-state asymmetric baselines while relying on strictly less
state information.

## Citing
If you want to cite this paper, use
```
@misc{ebi2025informedasymmetrica2c,
      title={Informed Asymmetric Actor-Critic: Leveraging Privileged Signals Beyond Full-State Access}, 
      author={Daniel Ebi and Gaspard Lambrechts and Damien Ernst and Klemens Böhm},
      year={2025},
      eprint={2509.26000},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2509.26000} 
}
```
