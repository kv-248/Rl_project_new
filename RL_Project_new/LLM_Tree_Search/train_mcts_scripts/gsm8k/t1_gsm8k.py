# #!/usr/bin/env python
# # coding: utf-8

# import argparse
# import jsonlines
# from tsllm.envs import get_env_answer_checker
# import numpy as np
# import random
# import os

# # ================================
# # Parse command-line arguments
# # ================================
# parser = argparse.ArgumentParser(description="Process MCTS rollouts for GSM8k: dedup + merge for policy & critic")
# parser.add_argument('--rollout_jsonl', required=True, help='Input: path to 0.jsonl from rollout')
# parser.add_argument('--dedup_jsonl', required=True, help='Output: deduplicated rollout')
# parser.add_argument('--policy_merge_jsonl', required=True, help='Output: merged data for SFT (policy)')
# parser.add_argument('--critic_merge_jsonl', required=True, help='Output: merged data for critic training')
# parser.add_argument('--policy_prior', default='/home/rl-group3/LLM_Tree_Search/tsllm/envs/gsm8k/train_data/sft_init.jsonl',
#                     help='Previous policy data (usually sft_init.jsonl)')
# parser.add_argument('--critic_prior', default='/home/rl-group3/LLM_Tree_Search/tsllm/offline_rl/gsm8k_data/processed/gsm8k_train_cot_sample_sft_k50_merged_dedup_sample17x1.jsonl',
#                     help='Previous critic data')
# parser.add_argument('--k', type=int, default=5, help='Number of samples to take from prior for critic merge')
# parser.add_argument('--seed', type=int, default=1, help='Random seed')

# args = parser.parse_args()

# # Set seed
# random.seed(args.seed)
# np.random.seed(args.seed)

# print(f"Processing rollout: {args.rollout_jsonl}")
# print(f"Dedup output:       {args.dedup_jsonl}")
# print(f"Policy merge:       {args.policy_merge_jsonl}")
# print(f"Critic merge:       {args.critic_merge_jsonl}")
# print(f"K = {args.k}\n")

# # ================================
# # 1. Deduplication
# # ================================
# check_fn = get_env_answer_checker("gsm8k")

# total_tokens = 0
# cnt = 0
# dedup_objs = []
# cnt_before_dedup = cnt_after_dedup = 0
# correct_cnt = 0

# with jsonlines.open(args.rollout_jsonl, "r") as reader:
#     for obj in reader:
#         total_tokens += obj["result"]["#token"]
#         cnt += 1
#         seen_texts = set()
#         new_answers = []
#         for o in obj["output"]:
#             cnt_before_dedup += 1
#             txt = o["text"]
#             if txt not in seen_texts:
#                 seen_texts.add(txt)
#                 cnt_after_dedup += 1
#                 o["correct"] = check_fn(obj["question"], obj["groundtruth"], txt)
#                 if o["correct"]:
#                     correct_cnt += 1
#                 new_answers.append(o)
#         obj.pop("output", None)
#         obj["answer"] = new_answers
#         dedup_objs.append(obj)

# print(f"Avg tokens per problem: {total_tokens / cnt:.2f}")
# print(f"Deduplication: {cnt_before_dedup} → {cnt_after_dedup} answers")
# print(f"Correct rate after dedup: {correct_cnt / cnt_after_dedup:.4f}")

# with jsonlines.open(args.dedup_jsonl, "w") as writer:
#     for obj in dedup_objs:
#         writer.write(obj)

# print(f"Saved deduplicated data: {args.dedup_jsonl}")

# # ================================
# # 2. Merge for Policy (SFT)
# # ================================
# obj_dict = {}
# with jsonlines.open(args.dedup_jsonl, "r") as reader:
#     for obj in reader:
#         obj_dict[obj["i"]] = obj

# added = 0
# with jsonlines.open(args.policy_prior, "r") as reader:
#     for i, prior_obj in enumerate(reader):
#         if i not in obj_dict:
#             continue  # safety
#         current = obj_dict[i]
#         assert current["question"] == prior_obj["question"]
#         seen = {a["text"] for a in current["answer"]}
#         if prior_obj["answer"][0]["text"] not in seen:
#             current["answer"].append(prior_obj["answer"][0])
#             added += 1

# print(f"Policy merge: added {added} new answers from prior")

# with jsonlines.open(args.policy_merge_jsonl, "w") as writer:
#     for obj in obj_dict.values():
#         writer.write(obj)

# print(f"Saved policy training data: {args.policy_merge_jsonl}")

# # ================================
# # 3. Merge for Critic
# # ================================
# obj_dict = {}
# with jsonlines.open(args.dedup_jsonl, "r") as reader:
#     for obj in reader:
#         obj_dict[obj["i"]] = obj

# added_critic = 0
# total_from_prior = 0

# with jsonlines.open(args.critic_prior, "r") as reader:
#     for i, prior_obj in enumerate(reader):
#         if i not in obj_dict:
#             continue
#         current = obj_dict[i]
#         assert current["question"] == prior_obj["question"]

#         seen = {a["text"] for a in current["answer"]}
#         answers = prior_obj["answer"]
#         total_from_prior += len(answers)

#         if len(answers) > args.k:
#             samples = np.random.choice(answers, args.k, replace=False)
#         else:
#             samples = answers

#         for a in samples:
#             if a["text"] not in seen:
#                 seen.add(a["text"])
#                 current["answer"].append(a)
#                 added_critic += 1

# print(f"Critic merge: sampled {total_from_prior} → added {added_critic} new answers (K={args.k})")

# with jsonlines.open(args.critic_merge_jsonl, "w") as writer:
#     for obj in obj_dict.values():
#         writer.write(obj)

# print(f"Saved critic training data: {args.critic_merge_jsonl}")
# print("All done!")


#!/usr/bin/env python
# coding: utf-8

import jsonlines
from tsllm.envs import get_env_answer_checker
import numpy as np
import random
import os

# ================================
# HARD-CODED PATHS
# ================================

# Root "save_dir" for this rollout batch
SAVE_DIR = "/home/rl-group3/LLM_Tree_Search/train_mcts_scripts/gsm8k/offline_rollouts_iter_for_new_mcts_aggregate"
# 0.jsonl produced by test_sft_and_v.py
rollout_jsonl = (
    SAVE_DIR
    + "/gsm8k/args0_seed7/no_terminal_reward/0.jsonl"
)

# Outputs we want to write
dedup_jsonl = SAVE_DIR + "/mcts_rollout-k1-dedup.jsonl"
policy_merge_jsonl = SAVE_DIR + "/mcts_rollout-k1-merge_train-dedup.jsonl"
critic_merge_jsonl = SAVE_DIR + "/mcts_rollout-k1-value-sl_train-dedup.jsonl"

# Prior data (policy / critic)
policy_prior = "/home/rl-group3/LLM_Tree_Search/tsllm/envs/gsm8k/train_data/sft_init.jsonl"
critic_prior = (
    "/home/rl-group3/LLM_Tree_Search/tsllm/offline_rl/gsm8k_data/processed/gsm8k_train_cot_sample_sft_k50_merged_dedup_sample17x1.jsonl"
)

# K for critic merge and random seed
K = 100
SEED = 1

# ================================
# Seed
# ================================
random.seed(SEED)
np.random.seed(SEED)

print(f"Processing rollout: {rollout_jsonl}")
print(f"Dedup output:       {dedup_jsonl}")
print(f"Policy merge:       {policy_merge_jsonl}")
print(f"Critic merge:       {critic_merge_jsonl}")
print(f"K = {K}\n")

# ================================
# 1. Deduplication
# ================================
check_fn = get_env_answer_checker("gsm8k")

total_tokens = 0
cnt = 0
dedup_objs = []
cnt_before_dedup = 0
cnt_after_dedup = 0
correct_cnt = 0

with jsonlines.open(rollout_jsonl, "r") as reader:
    for obj in reader:
        total_tokens += obj["result"]["#token"]
        cnt += 1
        seen_texts = set()
        new_answers = []
        for o in obj["output"]:
            cnt_before_dedup += 1
            txt = o["text"]
            if txt not in seen_texts:
                seen_texts.add(txt)
                cnt_after_dedup += 1
                o["correct"] = check_fn(obj["question"], obj["groundtruth"], txt)
                if o["correct"]:
                    correct_cnt += 1
                new_answers.append(o)
        obj.pop("output", None)
        obj["answer"] = new_answers
        dedup_objs.append(obj)

print(f"Avg tokens per problem: {total_tokens / cnt:.2f}")
print(f"Deduplication: {cnt_before_dedup} → {cnt_after_dedup} answers")
print(f"Correct rate after dedup: {correct_cnt / cnt_after_dedup:.4f}")

os.makedirs(os.path.dirname(dedup_jsonl), exist_ok=True)
with jsonlines.open(dedup_jsonl, "w") as writer:
    for obj in dedup_objs:
        writer.write(obj)

print(f"Saved deduplicated data: {dedup_jsonl}")

# ================================
# 2. Merge for Policy (SFT)
# ================================
obj_dict = {}
with jsonlines.open(dedup_jsonl, "r") as reader:
    for obj in reader:
        obj_dict[obj["i"]] = obj

added = 0
with jsonlines.open(policy_prior, "r") as reader:
    for i, prior_obj in enumerate(reader):
        if i not in obj_dict:
            continue  # safety
        current = obj_dict[i]
        assert current["question"] == prior_obj["question"]
        seen = {a["text"] for a in current["answer"]}
        # take the first answer from the policy_prior
        if prior_obj["answer"][0]["text"] not in seen:
            current["answer"].append(prior_obj["answer"][0])
            added += 1

print(f"Policy merge: added {added} new answers from prior")

with jsonlines.open(policy_merge_jsonl, "w") as writer:
    for obj in obj_dict.values():
        writer.write(obj)

print(f"Saved policy training data: {policy_merge_jsonl}")

# ================================
# 3. Merge for Critic
# ================================
obj_dict = {}
with jsonlines.open(dedup_jsonl, "r") as reader:
    for obj in reader:
        obj_dict[obj["i"]] = obj

added_critic = 0
total_from_prior = 0

with jsonlines.open(critic_prior, "r") as reader:
    for i, prior_obj in enumerate(reader):
        if i not in obj_dict:
            continue
        current = obj_dict[i]
        assert current["question"] == prior_obj["question"]

        seen = {a["text"] for a in current["answer"]}
        answers = prior_obj["answer"]
        total_from_prior += len(answers)

        if len(answers) > K:
            samples = np.random.choice(answers, K, replace=False)
        else:
            samples = answers

        for a in samples:
            if a["text"] not in seen:
                seen.add(a["text"])
                current["answer"].append(a)
                added_critic += 1

print(f"Critic merge: sampled {total_from_prior} → added {added_critic} new answers (K={K})")

with jsonlines.open(critic_merge_jsonl, "w") as writer:
    for obj in obj_dict.values():
        writer.write(obj)

print(f"Saved critic training data: {critic_merge_jsonl}")
print("All done!")
