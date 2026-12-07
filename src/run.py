import datetime
import os
import pprint
import re
import threading
import time
from types import SimpleNamespace as SN

import torch as th

from components.episode_buffer import ReplayBuffer
from components.transforms import OneHot
from controllers import REGISTRY as mac_REGISTRY
from learners import REGISTRY as le_REGISTRY
from runners import REGISTRY as r_REGISTRY
from utils.logging import Logger, PrefixedLogger
from utils.timehelper import time_left, time_str


def run(_run, _config, _log):
    _config = args_sanity_check(_config, _log)
    args = SN(**_config)
    if (args.evaluate or args.save_replay) and not args.checkpoint_path:
        raise ValueError("Evaluation requires checkpoint_path=<model directory>")
    args.device = "cuda" if args.use_cuda else "cpu"

    logger = Logger(_log)
    _log.info("Experiment Parameters:")
    _log.info("\n\n" + pprint.pformat(_config, indent=4, width=1) + "\n")

    env_name = args.env_args.get("map_name") or args.env_args.get("key")
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    args.unique_token = re.sub(r'[<>:"/\\|?*]', "_", f"{args.name}_{env_name}_seed{args.seed}_{timestamp}")

    if args.use_tensorboard:
        logger.setup_tb(os.path.join(args.local_results_path, "tb_logs", args.unique_token))
    logger.setup_sacred(_run)

    run_sequential(args=args, logger=logger)

    # Clean up after finishing
    print("Exiting Main")
    for t in threading.enumerate():
        if t.name != "MainThread":
            t.join(timeout=1)
    print("Exiting script")


def evaluate_sequential(args, runner):
    for _ in range(args.test_nepisode):
        runner.run(test_mode=True)
    if args.save_replay:
        runner.save_replay()
    runner.close_env()


def save_checkpoint(args, runner, learner, adv_learner, logger):
    save_path = os.path.join(args.local_results_path, "models", args.unique_token, str(runner.t_env))
    os.makedirs(save_path, exist_ok=True)
    logger.console_logger.info("Saving models to {}".format(save_path))
    learner.save_models(save_path)
    if runner.uses_learned_adversary:
        adversary_path = os.path.join(save_path, "adversary")
        os.makedirs(adversary_path, exist_ok=True)
        adv_learner.save_models(adversary_path)
    runner.save_models(save_path)


def run_sequential(args, logger):
    # The runner holds the environment and the Switcher.
    runner = r_REGISTRY[args.runner](args=args, logger=logger)

    env_info = runner.get_env_info()
    args.n_agents = env_info["n_agents"]
    args.n_actions = env_info["n_actions"]
    args.state_shape = env_info["state_shape"]

    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {"vshape": (env_info["n_actions"],), "group": "agents", "dtype": th.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    groups = {"agents": args.n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}
    buffer_device = "cpu" if args.buffer_cpu_only else args.device

    # The agents learn from the team reward; the Adversary learns from its negation.
    buffer_size = 1 if args.evaluate or args.save_replay else args.buffer_size
    buffer = ReplayBuffer(scheme, groups, buffer_size, env_info["episode_limit"] + 1,
                          preprocess=preprocess, device=buffer_device)
    adv_buffer = ReplayBuffer(scheme, groups, buffer_size, env_info["episode_limit"] + 1,
                              preprocess=preprocess, device=buffer_device)

    mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)
    mac_adv = mac_REGISTRY[args.mac](buffer.scheme, groups, args)
    runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, mac={"mac": mac, "mac_adv": mac_adv})

    learner = le_REGISTRY[args.learner](mac, buffer.scheme, logger, args)
    adv_learner = le_REGISTRY[args.learner](mac_adv, buffer.scheme, PrefixedLogger(logger, "adversary_"), args)
    if args.use_cuda:
        learner.cuda()
        adv_learner.cuda()

    if args.checkpoint_path != "":
        if not os.path.isdir(args.checkpoint_path):
            runner.close_env()
            raise FileNotFoundError(args.checkpoint_path)

        # Checkpoints are saved in sub-directories named after the time step
        timesteps = [int(name) for name in os.listdir(args.checkpoint_path)
                     if name.isdigit() and os.path.isdir(os.path.join(args.checkpoint_path, name))]
        if not timesteps:
            runner.close_env()
            raise ValueError("No timestep checkpoints found in {}".format(args.checkpoint_path))
        if args.load_step == 0:
            timestep_to_load = max(timesteps)
        else:
            timestep_to_load = min(timesteps, key=lambda x: abs(x - args.load_step))
        model_path = os.path.join(args.checkpoint_path, str(timestep_to_load))

        logger.console_logger.info("Loading model from {}".format(model_path))
        learner.load_models(model_path)
        if runner.uses_learned_adversary:
            adv_learner.load_models(os.path.join(model_path, "adversary"))
        runner.load_models(model_path)
        runner.t_env = timestep_to_load

        if args.evaluate or args.save_replay:
            runner.log_train_stats_t = runner.t_env
            evaluate_sequential(args, runner)
            logger.log_stat("episode", runner.t_env, runner.t_env)
            logger.print_recent_stats()
            logger.console_logger.info("Finished Evaluation")
            return

    # start training
    episode = 0
    last_test_T = -args.test_interval - 1
    last_log_T = 0
    model_save_time = 0

    start_time = time.time()
    last_time = start_time

    logger.console_logger.info("Beginning training for {} timesteps".format(args.t_max))

    while runner.t_env <= args.t_max:
        # Run for a whole episode at a time
        episode_batch, adv_episode_batch = runner.run(test_mode=False)
        buffer.insert_episode_batch(episode_batch)
        adv_buffer.insert_episode_batch(adv_episode_batch)

        if buffer.can_sample(args.batch_size):
            episode_sample = buffer.sample(args.batch_size)
            # Truncate batch to only filled timesteps
            episode_sample = episode_sample[:, :episode_sample.max_t_filled()]
            if episode_sample.device != args.device:
                episode_sample.to(args.device)
            learner.train(episode_sample, runner.t_env, episode)

        if adv_buffer.can_sample(args.batch_size) and runner.uses_learned_adversary:
            episode_sample = adv_buffer.sample(args.batch_size)
            episode_sample = episode_sample[:, :episode_sample.max_t_filled()]
            if episode_sample.device != args.device:
                episode_sample.to(args.device)
            adv_learner.train(episode_sample, runner.t_env, episode)

        # Execute test runs once in a while
        if (runner.t_env - last_test_T) / args.test_interval >= 1.0:
            logger.console_logger.info("t_env: {} / {}".format(runner.t_env, args.t_max))
            logger.console_logger.info("Estimated time left: {}. Time passed: {}".format(
                time_left(last_time, last_test_T, runner.t_env, args.t_max), time_str(time.time() - start_time)))
            last_time = time.time()
            last_test_T = runner.t_env
            for _ in range(args.test_nepisode):
                runner.run(test_mode=True)

        if args.save_model and (runner.t_env - model_save_time >= args.save_model_interval or model_save_time == 0):
            model_save_time = runner.t_env
            save_checkpoint(args, runner, learner, adv_learner, logger)

        episode += args.batch_size_run

        if (runner.t_env - last_log_T) >= args.log_interval:
            logger.log_stat("episode", episode, runner.t_env)
            logger.print_recent_stats()
            last_log_T = runner.t_env

    if args.final_evaluation:
        # Evaluate and save the final policy
        if last_test_T != runner.t_env:
            for _ in range(args.test_nepisode):
                runner.run(test_mode=True)
        if args.save_model and model_save_time != runner.t_env:
            save_checkpoint(args, runner, learner, adv_learner, logger)

    runner.close_env()
    logger.console_logger.info("Finished Training")


def args_sanity_check(config, _log):
    if config["use_cuda"] and not th.cuda.is_available():
        config["use_cuda"] = False
        _log.warning("CUDA flag use_cuda was switched OFF automatically because no CUDA devices are available!")
    return config
