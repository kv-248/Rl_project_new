import subprocess
import os
import json
import re
from datetime import datetime
import time  # For sleep
import shutil

BASE_DIR = "/home/rl-group3/LLM_Tree_Search/train_mcts_scripts/gsm8k"
ROLLOUT_BASE = os.path.join(BASE_DIR, "offline_rollouts_iter")
CT2_BASE = "/home/rl-group3/LLM_Tree_Search/train_mcts_scripts/gsm8k/ct2_cache/gpt2_sft_ep"
CRITIC_BASE = os.path.join(BASE_DIR, "checkpoints_critic/gpt2-value")
TOKENIZER_PATH = "vicgalle/gpt2-open-instruct-v1"
# ABSOLUTE PATHS — these are the real locations of your files
SFT_INIT = "/home/rl-group3/LLM_Tree_Search/tsllm/envs/gsm8k/train_data/sft_init.jsonl"
PRIOR_VALUE_DATA = "/home/rl-group3/LLM_Tree_Search/tsllm/offline_rl/gsm8k_data/processed/gsm8k_train_cot_sample_sft_k50_merged_dedup_sample17x1.jsonl"
NUM_ITERATIONS = 10
EPOCHS = 1
BATCH_SIZE = 4
GRAD_ACC = 4
SEQ_LEN = 512
SUMMARY_LOG = os.path.join(BASE_DIR, "iteration_summary.txt")
# Starting models
current_ct2 = f"{CT2_BASE}0_ct2"
current_critic = "Kartik12345/gpt2-gsm8k-critic"
def log(msg):
    """Helper to print with immediate flushing"""
    print(msg, flush=True)
def run(cmd, cwd=BASE_DIR, env=None, capture_output=False):
    """
    Runs a command.
    If capture_output is False: streams directly to console (ZERO LAG).
    If capture_output is True: captures stdout for processing but still prints it line-by-line.
    """
    log(f"\n{'='*80}")
    log(f"RUNNING: {' '.join(cmd)}")
    log(f"{'='*80}\n")
   
    # Ensure subprocesses don't buffer their output
    if env is None:
        env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    if capture_output:
        # We need the output text for parsing (Step 6)
        # bufsize=1 means line buffered
        p = subprocess.Popen(
            cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, env=env, bufsize=1
        )
        captured_lines = []
        # Iterate line by line and print immediately
        for line in p.stdout:
            print(line, end='', flush=True)
            captured_lines.append(line)
        p.wait()
        return p.returncode == 0, "".join(captured_lines)
    else:
        # We just want to see the output live (Steps 1-5)
        # stdout=None inherits the script's stdout, so it prints directly to terminal
        p = subprocess.Popen(cmd, cwd=cwd, env=env)
        p.wait()
        return p.returncode == 0, ""
    

def extract_metrics(text):
    m = re.search(r"c%: ([\d.]+)%", text)
    return float(m.group(1)) if m else 0.0





# main


log(f"STARTING {NUM_ITERATIONS} ITERATIONS | Summary → {SUMMARY_LOG}\n")
with open(SUMMARY_LOG, "w") as f:
    f.write("Iter\tc%\tPolicy CT2\n")
    

for it in range(1, NUM_ITERATIONS + 1):
    log(f"\n{'#'*100}")
    log(f"ITERATION {it}/{NUM_ITERATIONS}")
    log(f"{'#'*100}\n")
    save_dir = f"{ROLLOUT_BASE}_{it}"
    os.makedirs(save_dir, exist_ok=True)
    # 1. Rollout
    env = os.environ.copy()
    env['TEST_NO_TERMINAL'] = '1'
   
    success, _ = run([
        "torchrun", "--nproc_per_node=1", f"--master-port=2950{it}",
        "../../tsllm/offline_rl/test_sft_and_v.py",
        "--ct2_dir", current_ct2,
        "--critic_model_path", current_critic,
        "--tokenizer_path", TOKENIZER_PATH,
        "--save_dir", save_dir,
        "--env_name", "gsm8k",
        "--test", "False"
    ], env=env, capture_output=False)
    if not success:
        log("Rollout failed — skipping")
        continue
    # # 2. Process
    rollout_jsonl = f"{save_dir}/gsm8k/args0_seed7/no_terminal_reward/0.jsonl"
    dedup_jsonl = f"{save_dir}/mcts_rollout-k1-dedup.jsonl"
    policy_jsonl = f"{save_dir}/mcts_rollout-k1-merge_train-dedup.jsonl"
    critic_jsonl = f"{save_dir}/mcts_rollout-k1-value-sl_train-dedup.jsonl"
    success, _ = run([
        "python", "it1_gsm8k.py",
        "--rollout_jsonl", rollout_jsonl,
        "--dedup_jsonl", dedup_jsonl,
        "--policy_merge_jsonl", policy_jsonl,
        "--critic_merge_jsonl", critic_jsonl,
        "--k", ""
    ], capture_output=False)
    if not success:
        log("Processing failed — skipping")
        continue
    # # 3. Train Policy (SFT)
    ckpt_dir = f"/home/rl-group3/LLM_Tree_Search/train_mcts_scripts/gsm8k/checkpoints_sft/gpt2-open-instruct-v1"
    config = {
        "train": {
            "pre_sft_datapath": policy_jsonl,
            "epochs": EPOCHS,
            "train_epoch": EPOCHS,
            "sft_micro_batch_size": BATCH_SIZE,
            "gradient_accumulation_steps": GRAD_ACC,
            "seq_length": SEQ_LEN,
            "checkpoint_dir": ckpt_dir
        }
    }
   
    success, _ = run([
        "accelerate", "launch",  "--main_process_port" , "29601" , "--config_file", "mcts_gsm8k_llama_deepspeed.yaml",
        "train_gsm8k_sft.py", "--config", json.dumps(config)
    ], capture_output=False)
    if not success:
        log("SFT failed — continuing anyway")
       
    # Copy base config to checkpoint
    base_config = "/home/rl-group3/LLM_Tree_Search/new_gpt2-open-instruct/config.json"
    checkpoint_dir = f"{ckpt_dir}/checkpoint_0_ep0"
    os.makedirs(checkpoint_dir, exist_ok=True)
    shutil.copy(base_config, os.path.join(checkpoint_dir, "config.json"))
    log(f"COPIED CONFIG TO CHECKPOINT: {checkpoint_dir}/config.json")
    
    
    # 4. Convert to CT2
    new_ct2 = f"{CT2_BASE}{it}_ct2"
    success, _ = run([
        "ct2-transformers-converter",
        "--model", checkpoint_dir,
        "--output_dir", new_ct2,
        "--quantization", "float16", "--force"
    ], capture_output=False)
    if success:
        current_ct2 = new_ct2
        log(f"UPDATED POLICY → {current_ct2}")
    else:
        log("CT2 conversion failed — keeping old model")
        
        
    # 5. (Optional) Train Critic
    if it % 1 == 0:
        critic_dir = f"{CRITIC_BASE}"
        critic_config = {
            "train": {
                "pre_onpolicy_datapath": critic_jsonl,
                "epochs": EPOCHS,
                "train_epoch": EPOCHS,
                "micro_batch_size": BATCH_SIZE,
                "gradient_accumulation_steps": GRAD_ACC,
                "checkpoint_dir": critic_dir
            }
        }
        run([
            "accelerate", "launch", "--main_process_port" , "29602" , "--config_file", "mcts_gsm8k_llama_deepspeed.yaml",
            "train_gsm8k_critic.py", "--config", json.dumps(critic_config)
        ], capture_output=False)
       
        current_critic = f"{critic_dir}/checkpoint_0_ep0"
        

    # 6. Test (We need capture_output=True here to get the score)
    log("\n" + "="*80)
    log("RUNNING TEST (capturing score...)")
    log("="*80 + "\n")
    success, test_output = run([
        "torchrun", "--nproc_per_node=1", f"--master-port=2951{it}",
        "../../tsllm/offline_rl/test_sft_and_v.py",
        "--ct2_dir", current_ct2,
        "--critic_model_path", current_critic,
        "--tokenizer_path", TOKENIZER_PATH,
        "--save_dir", f"/tmp/test_iter{it}",
        "--env_name", "gsm8k",
        "--test", "True"
    ], env=env ,  capture_output=True)
    
    c_percent = extract_metrics(test_output)
    
    
    log(f"\nFINAL c% AFTER ITERATION {it}: {c_percent:.2f}%\n")
    
    
    with open(SUMMARY_LOG, "a") as f:
        f.write(f"{it}\t{c_percent:.2f}\t{os.path.basename(current_ct2)}\n")
        

log("ALL DONE! Check iteration_summary.txt")