#!/bin/bash
# ═══════════════════════════════════════════════════════════
# Auto-generated λ analysis jobs
# Total jobs: 28  |  GPUs: ['0', '1', '2', '3', '4', '5', '6', '7']
# Mode: all  |  Task modes: ['easy', 'hard']
# ═══════════════════════════════════════════════════════════

mkdir -p ./outputs/lambda_analysis

# [1/28] GPU 0: fixed_lambda_0.01_easy
mkdir -p ./outputs/lambda_analysis/fixed
CUDA_VISIBLE_DEVICES=0 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode easy \
    --lambda-schedule constant \
    --grl-max-lambda 0.01 \
    --include-val-subjects \
    --exp-name fixed_lambda_0.01_easy \
    --output-dir ./outputs/lambda_analysis/fixed/fixed_lambda_0.01_easy \
    > ./outputs/lambda_analysis/fixed/fixed_lambda_0.01_easy.log 2>&1 &

# [2/28] GPU 1: fixed_lambda_0.01_hard
mkdir -p ./outputs/lambda_analysis/fixed
CUDA_VISIBLE_DEVICES=1 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode hard \
    --lambda-schedule constant \
    --grl-max-lambda 0.01 \
    --include-val-subjects \
    --exp-name fixed_lambda_0.01_hard \
    --output-dir ./outputs/lambda_analysis/fixed/fixed_lambda_0.01_hard \
    > ./outputs/lambda_analysis/fixed/fixed_lambda_0.01_hard.log 2>&1 &

# [3/28] GPU 2: fixed_lambda_0.05_easy
mkdir -p ./outputs/lambda_analysis/fixed
CUDA_VISIBLE_DEVICES=2 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode easy \
    --lambda-schedule constant \
    --grl-max-lambda 0.05 \
    --include-val-subjects \
    --exp-name fixed_lambda_0.05_easy \
    --output-dir ./outputs/lambda_analysis/fixed/fixed_lambda_0.05_easy \
    > ./outputs/lambda_analysis/fixed/fixed_lambda_0.05_easy.log 2>&1 &

# [4/28] GPU 3: fixed_lambda_0.05_hard
mkdir -p ./outputs/lambda_analysis/fixed
CUDA_VISIBLE_DEVICES=3 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode hard \
    --lambda-schedule constant \
    --grl-max-lambda 0.05 \
    --include-val-subjects \
    --exp-name fixed_lambda_0.05_hard \
    --output-dir ./outputs/lambda_analysis/fixed/fixed_lambda_0.05_hard \
    > ./outputs/lambda_analysis/fixed/fixed_lambda_0.05_hard.log 2>&1 &

# [5/28] GPU 4: fixed_lambda_0.1_easy
mkdir -p ./outputs/lambda_analysis/fixed
CUDA_VISIBLE_DEVICES=4 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode easy \
    --lambda-schedule constant \
    --grl-max-lambda 0.1 \
    --include-val-subjects \
    --exp-name fixed_lambda_0.1_easy \
    --output-dir ./outputs/lambda_analysis/fixed/fixed_lambda_0.1_easy \
    > ./outputs/lambda_analysis/fixed/fixed_lambda_0.1_easy.log 2>&1 &

# [6/28] GPU 5: fixed_lambda_0.1_hard
mkdir -p ./outputs/lambda_analysis/fixed
CUDA_VISIBLE_DEVICES=5 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode hard \
    --lambda-schedule constant \
    --grl-max-lambda 0.1 \
    --include-val-subjects \
    --exp-name fixed_lambda_0.1_hard \
    --output-dir ./outputs/lambda_analysis/fixed/fixed_lambda_0.1_hard \
    > ./outputs/lambda_analysis/fixed/fixed_lambda_0.1_hard.log 2>&1 &

# [7/28] GPU 6: fixed_lambda_0.5_easy
mkdir -p ./outputs/lambda_analysis/fixed
CUDA_VISIBLE_DEVICES=6 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode easy \
    --lambda-schedule constant \
    --grl-max-lambda 0.5 \
    --include-val-subjects \
    --exp-name fixed_lambda_0.5_easy \
    --output-dir ./outputs/lambda_analysis/fixed/fixed_lambda_0.5_easy \
    > ./outputs/lambda_analysis/fixed/fixed_lambda_0.5_easy.log 2>&1 &

# [8/28] GPU 7: fixed_lambda_0.5_hard
mkdir -p ./outputs/lambda_analysis/fixed
CUDA_VISIBLE_DEVICES=7 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode hard \
    --lambda-schedule constant \
    --grl-max-lambda 0.5 \
    --include-val-subjects \
    --exp-name fixed_lambda_0.5_hard \
    --output-dir ./outputs/lambda_analysis/fixed/fixed_lambda_0.5_hard \
    > ./outputs/lambda_analysis/fixed/fixed_lambda_0.5_hard.log 2>&1 &

# [9/28] GPU 0: fixed_lambda_1_easy
mkdir -p ./outputs/lambda_analysis/fixed
CUDA_VISIBLE_DEVICES=0 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode easy \
    --lambda-schedule constant \
    --grl-max-lambda 1.0 \
    --include-val-subjects \
    --exp-name fixed_lambda_1_easy \
    --output-dir ./outputs/lambda_analysis/fixed/fixed_lambda_1_easy \
    > ./outputs/lambda_analysis/fixed/fixed_lambda_1_easy.log 2>&1 &

# [10/28] GPU 1: fixed_lambda_1_hard
mkdir -p ./outputs/lambda_analysis/fixed
CUDA_VISIBLE_DEVICES=1 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode hard \
    --lambda-schedule constant \
    --grl-max-lambda 1.0 \
    --include-val-subjects \
    --exp-name fixed_lambda_1_hard \
    --output-dir ./outputs/lambda_analysis/fixed/fixed_lambda_1_hard \
    > ./outputs/lambda_analysis/fixed/fixed_lambda_1_hard.log 2>&1 &

# [11/28] GPU 2: fixed_lambda_2_easy
mkdir -p ./outputs/lambda_analysis/fixed
CUDA_VISIBLE_DEVICES=2 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode easy \
    --lambda-schedule constant \
    --grl-max-lambda 2.0 \
    --include-val-subjects \
    --exp-name fixed_lambda_2_easy \
    --output-dir ./outputs/lambda_analysis/fixed/fixed_lambda_2_easy \
    > ./outputs/lambda_analysis/fixed/fixed_lambda_2_easy.log 2>&1 &

# [12/28] GPU 3: fixed_lambda_2_hard
mkdir -p ./outputs/lambda_analysis/fixed
CUDA_VISIBLE_DEVICES=3 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode hard \
    --lambda-schedule constant \
    --grl-max-lambda 2.0 \
    --include-val-subjects \
    --exp-name fixed_lambda_2_hard \
    --output-dir ./outputs/lambda_analysis/fixed/fixed_lambda_2_hard \
    > ./outputs/lambda_analysis/fixed/fixed_lambda_2_hard.log 2>&1 &

# [13/28] GPU 4: sched_constant_easy
mkdir -p ./outputs/lambda_analysis/schedule
CUDA_VISIBLE_DEVICES=4 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode easy \
    --lambda-schedule constant \
    --grl-max-lambda 1.0 \
    --include-val-subjects \
    --exp-name sched_constant_easy \
    --output-dir ./outputs/lambda_analysis/schedule/sched_constant_easy \
    > ./outputs/lambda_analysis/schedule/sched_constant_easy.log 2>&1 &

# [14/28] GPU 5: sched_constant_hard
mkdir -p ./outputs/lambda_analysis/schedule
CUDA_VISIBLE_DEVICES=5 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode hard \
    --lambda-schedule constant \
    --grl-max-lambda 1.0 \
    --include-val-subjects \
    --exp-name sched_constant_hard \
    --output-dir ./outputs/lambda_analysis/schedule/sched_constant_hard \
    > ./outputs/lambda_analysis/schedule/sched_constant_hard.log 2>&1 &

# [15/28] GPU 6: sched_linear_easy
mkdir -p ./outputs/lambda_analysis/schedule
CUDA_VISIBLE_DEVICES=6 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode easy \
    --lambda-schedule linear \
    --grl-max-lambda 1.0 \
    --include-val-subjects \
    --exp-name sched_linear_easy \
    --output-dir ./outputs/lambda_analysis/schedule/sched_linear_easy \
    > ./outputs/lambda_analysis/schedule/sched_linear_easy.log 2>&1 &

# [16/28] GPU 7: sched_linear_hard
mkdir -p ./outputs/lambda_analysis/schedule
CUDA_VISIBLE_DEVICES=7 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode hard \
    --lambda-schedule linear \
    --grl-max-lambda 1.0 \
    --include-val-subjects \
    --exp-name sched_linear_hard \
    --output-dir ./outputs/lambda_analysis/schedule/sched_linear_hard \
    > ./outputs/lambda_analysis/schedule/sched_linear_hard.log 2>&1 &

# [17/28] GPU 0: sched_sigmoid_easy
mkdir -p ./outputs/lambda_analysis/schedule
CUDA_VISIBLE_DEVICES=0 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode easy \
    --lambda-schedule sigmoid \
    --grl-max-lambda 1.0 \
    --include-val-subjects \
    --exp-name sched_sigmoid_easy \
    --output-dir ./outputs/lambda_analysis/schedule/sched_sigmoid_easy \
    > ./outputs/lambda_analysis/schedule/sched_sigmoid_easy.log 2>&1 &

# [18/28] GPU 1: sched_sigmoid_hard
mkdir -p ./outputs/lambda_analysis/schedule
CUDA_VISIBLE_DEVICES=1 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode hard \
    --lambda-schedule sigmoid \
    --grl-max-lambda 1.0 \
    --include-val-subjects \
    --exp-name sched_sigmoid_hard \
    --output-dir ./outputs/lambda_analysis/schedule/sched_sigmoid_hard \
    > ./outputs/lambda_analysis/schedule/sched_sigmoid_hard.log 2>&1 &

# [19/28] GPU 2: sched_step_easy
mkdir -p ./outputs/lambda_analysis/schedule
CUDA_VISIBLE_DEVICES=2 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode easy \
    --lambda-schedule step \
    --grl-max-lambda 1.0 \
    --include-val-subjects \
    --exp-name sched_step_easy \
    --output-dir ./outputs/lambda_analysis/schedule/sched_step_easy \
    > ./outputs/lambda_analysis/schedule/sched_step_easy.log 2>&1 &

# [20/28] GPU 3: sched_step_hard
mkdir -p ./outputs/lambda_analysis/schedule
CUDA_VISIBLE_DEVICES=3 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode hard \
    --lambda-schedule step \
    --grl-max-lambda 1.0 \
    --include-val-subjects \
    --exp-name sched_step_hard \
    --output-dir ./outputs/lambda_analysis/schedule/sched_step_hard \
    > ./outputs/lambda_analysis/schedule/sched_step_hard.log 2>&1 &

# [21/28] GPU 4: maxlambda_0.1_easy
mkdir -p ./outputs/lambda_analysis/max_lambda
CUDA_VISIBLE_DEVICES=4 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode easy \
    --lambda-schedule sigmoid \
    --grl-max-lambda 0.1 \
    --include-val-subjects \
    --exp-name maxlambda_0.1_easy \
    --output-dir ./outputs/lambda_analysis/max_lambda/maxlambda_0.1_easy \
    > ./outputs/lambda_analysis/max_lambda/maxlambda_0.1_easy.log 2>&1 &

# [22/28] GPU 5: maxlambda_0.1_hard
mkdir -p ./outputs/lambda_analysis/max_lambda
CUDA_VISIBLE_DEVICES=5 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode hard \
    --lambda-schedule sigmoid \
    --grl-max-lambda 0.1 \
    --include-val-subjects \
    --exp-name maxlambda_0.1_hard \
    --output-dir ./outputs/lambda_analysis/max_lambda/maxlambda_0.1_hard \
    > ./outputs/lambda_analysis/max_lambda/maxlambda_0.1_hard.log 2>&1 &

# [23/28] GPU 6: maxlambda_0.5_easy
mkdir -p ./outputs/lambda_analysis/max_lambda
CUDA_VISIBLE_DEVICES=6 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode easy \
    --lambda-schedule sigmoid \
    --grl-max-lambda 0.5 \
    --include-val-subjects \
    --exp-name maxlambda_0.5_easy \
    --output-dir ./outputs/lambda_analysis/max_lambda/maxlambda_0.5_easy \
    > ./outputs/lambda_analysis/max_lambda/maxlambda_0.5_easy.log 2>&1 &

# [24/28] GPU 7: maxlambda_0.5_hard
mkdir -p ./outputs/lambda_analysis/max_lambda
CUDA_VISIBLE_DEVICES=7 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode hard \
    --lambda-schedule sigmoid \
    --grl-max-lambda 0.5 \
    --include-val-subjects \
    --exp-name maxlambda_0.5_hard \
    --output-dir ./outputs/lambda_analysis/max_lambda/maxlambda_0.5_hard \
    > ./outputs/lambda_analysis/max_lambda/maxlambda_0.5_hard.log 2>&1 &

# [25/28] GPU 0: maxlambda_1_easy
mkdir -p ./outputs/lambda_analysis/max_lambda
CUDA_VISIBLE_DEVICES=0 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode easy \
    --lambda-schedule sigmoid \
    --grl-max-lambda 1.0 \
    --include-val-subjects \
    --exp-name maxlambda_1_easy \
    --output-dir ./outputs/lambda_analysis/max_lambda/maxlambda_1_easy \
    > ./outputs/lambda_analysis/max_lambda/maxlambda_1_easy.log 2>&1 &

# [26/28] GPU 1: maxlambda_1_hard
mkdir -p ./outputs/lambda_analysis/max_lambda
CUDA_VISIBLE_DEVICES=1 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode hard \
    --lambda-schedule sigmoid \
    --grl-max-lambda 1.0 \
    --include-val-subjects \
    --exp-name maxlambda_1_hard \
    --output-dir ./outputs/lambda_analysis/max_lambda/maxlambda_1_hard \
    > ./outputs/lambda_analysis/max_lambda/maxlambda_1_hard.log 2>&1 &

# [27/28] GPU 2: maxlambda_2_easy
mkdir -p ./outputs/lambda_analysis/max_lambda
CUDA_VISIBLE_DEVICES=2 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode easy \
    --lambda-schedule sigmoid \
    --grl-max-lambda 2.0 \
    --include-val-subjects \
    --exp-name maxlambda_2_easy \
    --output-dir ./outputs/lambda_analysis/max_lambda/maxlambda_2_easy \
    > ./outputs/lambda_analysis/max_lambda/maxlambda_2_easy.log 2>&1 &

# [28/28] GPU 3: maxlambda_2_hard
mkdir -p ./outputs/lambda_analysis/max_lambda
CUDA_VISIBLE_DEVICES=3 \
    nohup python scripts/run_loso.py \
    --config configs/default.yaml \
    --task-mode hard \
    --lambda-schedule sigmoid \
    --grl-max-lambda 2.0 \
    --include-val-subjects \
    --exp-name maxlambda_2_hard \
    --output-dir ./outputs/lambda_analysis/max_lambda/maxlambda_2_hard \
    > ./outputs/lambda_analysis/max_lambda/maxlambda_2_hard.log 2>&1 &

echo "All jobs launched. Check logs in ./outputs/lambda_analysis/"
wait
echo "All jobs finished."
