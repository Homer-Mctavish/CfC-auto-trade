# --- CfC Policy Network for Execution (RLlib / TF) ---
import tensorflow as tf
import ncps.tf
from ray.rllib.models.tf.recurrent_net import RecurrentNetwork
from ray.rllib.models.modelv2 import ModelV2
from ray.rllib.utils.annotations import override
import numpy as np

class ExecCfCPolicy(RecurrentNetwork):
    """
    CfC policy that ingests execution features:
      obs_t = concat[
        alpha_summary_k,        # e.g., [p_long, p_short, alpha_ev, decayed versions...]
        market_state_k,         # spread, depth proxy, last trade dir/size, short vol/ATR...
        dt_scalar,              # seconds since last event/bar
        position_risk_k         # inventory, time-to-close, drawdown state...
      ]
    Outputs discrete action logits + state-value.
    """
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        super().__init__(obs_space, action_space, num_outputs, model_config, name)

        cfg = model_config.get("custom_model_config", {})
        self.cell_size = int(cfg.get("cell_size", 128))
        self.obs_dim   = int(cfg.get("obs_dim"))        # REQUIRED
        self.n_actions = int(cfg.get("n_actions"))      # REQUIRED

        # --- Inputs (B, T, F), (B, H), (B,)
        inputs   = tf.keras.layers.Input(shape=(None, self.obs_dim), name="inputs")
        state_in = tf.keras.layers.Input(shape=(self.cell_size,), name="h")
        seq_in   = tf.keras.layers.Input(shape=(), dtype=tf.int32, name="seq_in")

        # --- Optional preproc (time-distributed MLP)
        pre = tf.keras.Sequential([
            tf.keras.layers.Input((self.obs_dim,)),
            tf.keras.layers.Dense(256, activation="silu"),
            tf.keras.layers.Dense(128, activation="silu"),
        ], name="pre")
        x = tf.keras.layers.TimeDistributed(pre, name="td_pre")(inputs)

        # --- CfC core
        rnn = ncps.tf.CfC(
            self.cell_size, return_sequences=True, return_state=True, name="cfc"
        )
        rnn_out, h_next = rnn(
            inputs=x,
            mask=tf.sequence_mask(seq_in),
            initial_state=[state_in],
        )

        # --- Heads (per time step)
        logits = tf.keras.layers.Dense(self.n_actions, name="pi")(rnn_out)
        values = tf.keras.layers.Dense(1, name="v")(rnn_out)

        self.rnn_model = tf.keras.Model(
            inputs=[inputs, seq_in, state_in],
            outputs=[logits, values, h_next],
            name="ExecCfCPolicy"
        )

    @override(RecurrentNetwork)
    def forward_rnn(self, inputs, state, seq_lens):
        # RLlib will feed (B*T, F) flattened; it reshapes internally to (B, T, F)
        out_logits, out_v, h_next = self.rnn_model([inputs, seq_lens] + state)
        self._value_out = out_v
        return out_logits, [h_next]

    @override(ModelV2)
    def get_initial_state(self):
        return [np.zeros(self.cell_size, np.float32)]

    @override(ModelV2)
    def value_function(self):
        # RLlib expects shape (B*T,)
        return tf.reshape(self._value_out, [-1])
