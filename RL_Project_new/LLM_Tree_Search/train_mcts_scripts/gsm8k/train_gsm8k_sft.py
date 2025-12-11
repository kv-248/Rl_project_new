from tsllm.rl.trainer.mcts_trainer_traj_ct2_sft import AccelerateMCTSTrainer
from tsllm.rl.config import RLConfig
from tsllm.model.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
replace_llama_attn_with_flash_attn()

config = {
    "model": {
        "model_path": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        
    },
    "tokenizer": {
        "tokenizer_path": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "padding_side": "right",
    },
    "optimizer": {
        "name": "adamw",
        "kwargs": {
            "lr": 2e-05,
            "betas": [0.9, 0.999],
            "eps": 1e-08,
            "weight_decay": 0.0,
        },
    },
    "scheduler": {"name": "cosine_warmup", "kwargs": {"warmup_ratio": 0.03}},
    "train": {
        "pre_sft_datapath": "../../tsllm/envs/gsm8k/train_data/sft_init.jsonl",
        "env_name": "gsm8k",
        "epochs": 1,
        "train_epoch": 1,
        "micro_batch_size":2,
        "sft_micro_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "seq_length": 1024,
        "eval_interval": 1,
        "sft_loss_coef": 1.0,
        "checkpoint_interval": 1,
        "checkpoint_dir": "./checkpoints_sft_iteration1_llama_inc_seq_len/TinyLlama-1.1B-Chat-v1.0",
        "save_optimizer": False,
        "project_name": "tmp_for_check",
        "tracker": "tensorboard",
        "logging_dir": "logs/",
        "sft_per_problem_max_size": 1000,
    },
    "mcts": {},
    "env": {},
}

# config = RLConfig.from_json("gsm8k_sft_config.json")
config = RLConfig.from_dict(config)
trainer = AccelerateMCTSTrainer(config)

trainer.learn()
