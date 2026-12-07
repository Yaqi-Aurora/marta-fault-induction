#!/usr/bin/env bash
# Train MARTA on the main experiments.
#
#   bash scripts/run_main_experiments.sh                    # all experiments
#   bash scripts/run_main_experiments.sh lbf_qmix tj_vdn    # selected experiments
#   SEEDS="0 1 2" bash scripts/run_main_experiments.sh mpe_qmix
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=${SEEDS:-"0"}
EXPERIMENTS="tj_qmix tj_vdn lbf_qmix lbf_vdn mpe_qmix mpe_vdn mpe_maddpg
             smac_3m_qmix smac_3m_vdn smac_8m_qmix smac_8m_vdn smac_2s3z_qmix smac_2s3z_vdn"

experiment_args() {
  case "$1" in
    tj_qmix)        echo "--config=marta_qmix --env-config=traffic_junction with env_args.n_max=6 fix_fault_agent=True fault_probability=0.1" ;;
    tj_vdn)         echo "--config=marta_vdn --env-config=traffic_junction with env_args.n_max=4 fault_probability=0.1 td_loss=mse" ;;
    lbf_qmix)       echo "--config=marta_qmix --env-config=lbf with fault_probability=0.2 lr=0.0001 batch_size=32 grad_norm_clip=5 epsilon_anneal_time=200000" ;;
    lbf_vdn)        echo "--config=marta_vdn --env-config=lbf with fault_probability=0.4 batch_size=32 td_loss=mse" ;;
    mpe_qmix)       echo "--config=marta_qmix --env-config=mpe with fix_fault_agent=True fault_probability=0.1" ;;
    mpe_vdn)        echo "--config=marta_vdn --env-config=mpe with fault_probability=0.4 td_loss=mse" ;;
    mpe_maddpg)     echo "--config=marta_maddpg --env-config=mpe with fault_probability=0.4" ;;
    smac_3m_qmix)   echo "--config=marta_qmix --env-config=sc2 with env_args.map_name=3m fault_probability=0.2 fault_termination_probability=0.2 batch_size=32 epsilon_anneal_time=50000" ;;
    smac_3m_vdn)    echo "--config=marta_vdn --env-config=sc2 with env_args.map_name=3m fix_fault_agent=True fault_probability=0.4 switch_cost=0.05" ;;
    smac_8m_qmix)   echo "--config=marta_qmix --env-config=sc2 with env_args.map_name=8m fault_probability=0.2 lr=0.0003 t_max=2100000" ;;
    smac_8m_vdn)    echo "--config=marta_vdn --env-config=sc2 with env_args.map_name=8m fix_fault_agent=True fault_probability=0.2" ;;
    smac_2s3z_qmix) echo "--config=marta_qmix --env-config=sc2 with env_args.map_name=2s3z fault_probability=0.2" ;;
    smac_2s3z_vdn)  echo "--config=marta_vdn --env-config=sc2 with env_args.map_name=2s3z fix_fault_agent=True fault_probability=0.6 fault_termination_probability=0.6 switch_cost=0.05 batch_size=32" ;;
    *) echo "Unknown experiment: $1" >&2; exit 1 ;;
  esac
}

for name in ${*:-$EXPERIMENTS}; do experiment_args "$name" > /dev/null; done

for name in ${*:-$EXPERIMENTS}; do
  for seed in $SEEDS; do
    echo "=== $name, seed $seed ==="
    # shellcheck disable=SC2046
    python src/main.py $(experiment_args "$name") seed="$seed"
  done
done
