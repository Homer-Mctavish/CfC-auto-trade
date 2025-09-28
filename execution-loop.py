# --- Evaluation loop adapted to execution env ---
def evaluate_exec(algo, rnn_cell_size, n_episodes=10, staleness_noise=0.0, apply_filter=True):
    """
    Expects an env registered as 'exec_env' that:
      - observation: concat alpha/market/dt/position_risk (float32 vector)
      - action space: Discrete(n_actions) for execution choices
      - reward: net PnL - penalties (inventory, impact, latency SLO, etc.)
    """
    import numpy as np
    env = gymnasium.make("exec_env")   # your env wrapper
    init_state = [np.zeros(rnn_cell_size, np.float32)] if rnn_cell_size else None
    state = init_state
    obs, info = env.reset()
    ep, ep_rewards, reward = 0, [], 0.0

    while ep < n_episodes:
        o = obs
        if staleness_noise > 0.0:
            # Example: jitter dt and spread components to test robustness
            o = o.copy()
            o[-1] += np.random.normal(0, staleness_noise)    # assuming last dim is dt
        if apply_filter:
            filt = algo.workers.local_worker().filters.get("default_policy")
            o = filt(o, update=False)

        if rnn_cell_size is None:
            action = algo.compute_single_action(o, explore=False, policy_id="default_policy")
        else:
            action, state, _ = algo.compute_single_action(
                o, state=state, explore=False, policy_id="default_policy"
            )

        obs, r, terminated, truncated, info = env.step(action)
        reward += r
        if terminated or truncated:
            ep += 1
            obs, info = env.reset()
            state = init_state
            ep_rewards.append(reward)
            reward = 0.0
    return float(np.mean(ep_rewards))
