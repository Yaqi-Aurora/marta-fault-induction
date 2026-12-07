# MARTA

Code for the ICML 2026 paper **Learning Robust Multi-Agent Policies via Selective Adversarial Fault Induction**.

MARTA (Multi-Agent Robust Training Algorithm) makes cooperative multi-agent policies robust to agent malfunctions.
During training, a *Switcher* learns when, and which agent, to make malfunction, and an *Adversary* controls the
malfunctioning agent. The team learns to perform well despite these faults.

## Installation

```bash
conda create -n marta python=3.8 -y
conda activate marta
pip install "pip==23.3.1" "setuptools==65.5.0" "wheel==0.38.4"
pip install -r requirements.txt
```

For SMAC, install StarCraft II (4.10) and the SMAC maps as described in the
[SMAC repository](https://github.com/oxwhirl/smac), then:

```bash
pip install pysc2==4.0.0 "smac @ git+https://github.com/oxwhirl/smac.git@d6aab33f76abc3849c50463a8592a84f59a5ef84"
```

## Usage

```bash
python src/main.py --config=marta_qmix --env-config=lbf with seed=0 fault_probability=0.2
```

`--config` selects the backbone (`marta_qmix`, `marta_vdn`, `marta_maddpg`) and `--env-config` the environment
(`lbf`, `traffic_junction`, `mpe`, `sc2`). Any option in [`src/config`](src/config) can be set after `with`.
Logs and models are saved in `results/`; add `checkpoint_path=results/models/<run> evaluate=True` to evaluate a
saved model.

To run the main experiments:

```bash
bash scripts/run_main_experiments.sh                    # all experiments
bash scripts/run_main_experiments.sh lbf_qmix tj_vdn    # selected experiments
SEEDS="0 1 2" bash scripts/run_main_experiments.sh mpe_qmix
```

## Code

| File | Content |
|---|---|
| [`src/runners/marta_runner.py`](src/runners/marta_runner.py) | Episodes with the Switcher, the Adversary and agent malfunctions |
| [`src/learners/switcher.py`](src/learners/switcher.py) | Switcher (discrete soft actor-critic) |
| [`src/learners/q_learner.py`](src/learners/q_learner.py) | QMIX / VDN learner, used for the team and the Adversary |
| [`src/learners/maddpg_learner.py`](src/learners/maddpg_learner.py) | MADDPG learner, used for the team and the Adversary |

## Citation

```bibtex
@inproceedings{mguni2026marta,
  title     = {Learning Robust Multi-Agent Policies via Selective Adversarial Fault Induction},
  author    = {Mguni, David and Sun, Yaqi and Chen, Haojun and Yang, Wanrong and Darabi, Amir and
               Orimoloye, Larry Olanrewaju and Yang, Yaodong},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  year      = {2026}
}
```

## Acknowledgements

This code builds on [PyMARL](https://github.com/oxwhirl/pymarl) and [EPyMARL](https://github.com/uoe-agents/epymarl),
and is released under the [Apache 2.0 license](LICENSE).
