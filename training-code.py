# --- RLlib training scaffold (PPO) for execution policy ---
from ray.rllib.algorithms.ppo import PPO
from ray.tune.registry import register_env
from ray.rllib.models import ModelCatalog

def run_exec_training(num_iters=500):
    # 1) Register env + model
    ModelCatalog.register_custom_model("exec_cfc_policy", ExecCfCPolicy)
    register_env("exec_env", lambda cfg: make_execution_env(cfg))  # <- your env factory

    # 2) Figure out dims from your env spec (or pass via config)
    obs_dim   = 1 +  (len_alpha + len_market + len_position_risk)  # '+1' for dt
    n_actions = 6   # e.g., {Hold, MKT Enter Long, MKT Exit, LMT Enter, Cancel/Repost, Reduce Size}

    # 3) PPO config (similar structure as tutorial)
    config = {
        "env": "exec_env",
        "gamma": 0.99,
        "num_gpus": 1,
        "num_workers": 8,
        "num_envs_per_worker": 2,
        "lambda": 0.95,
        "kl_coeff": 1.0,
        "num_sgd_iter": 32,
        "lr": 5e-4,
        "vf_loss_coeff": 0.5,
        "clip_param": 0.1,
        "sgd_minibatch_size": 2048,
        "train_batch_size": 32768,
        "grad_clip": 0.5,
        "batch_mode": "truncate_episodes",
        "observation_filter": "MeanStdFilter",
        "framework": "tf",                # keep TF to match CfC layer
        "model": {
            "vf_share_layers": True,
            "custom_model": "exec_cfc_policy",
            "max_seq_len": 64,            # important for RNN BPTT
            "custom_model_config": {
                "cell_size": 128,
                "obs_dim": obs_dim,
                "n_actions": n_actions,
            },
        },
        # Optional exploration/entropy tweaks:
        # "entropy_coeff": 0.001,
    }

    algo = PPO(config=config)
    history = {"iter": [], "reward": [], "reward_stale": []}
    for it in range(1, num_iters + 1):
        algo.train()
        if it % 10 == 0 or it == 1:
            history["iter"].append(it)
            r = evaluate_exec(algo, rnn_cell_size=128, staleness_noise=0.0)
            rs = evaluate_exec(algo, rnn_cell_size=128, staleness_noise=0.1)
            history["reward"].append(r)
            history["reward_stale"].append(rs)
            print(f"[Exec CfC] iter {it}  reward {r:.3f}  stale {rs:.3f}")
    return history
