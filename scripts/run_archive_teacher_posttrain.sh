#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "$0")" && pwd)
training=$(dirname "$root")
outputs=${DG_OUTPUTS:-$root}
workbench=${DG_WORKBENCH:-$training}
export DG_PYTHON="${DG_PYTHON:-$training/venv/bin/python}"
export PYTHONPATH="$root:$workbench${PYTHONPATH:+:$PYTHONPATH}"
export DG_DATA="${DG_DATA:-$root/data}" DG_MAX_PROMPT=3072 DG_MAX_RESPONSE=160
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export DG_STUDENT_GPUS=1
cd "$root"

base="${DG_BASE_CHECKPOINT:-$workbench/private/baseline-stage/weights/Qwen3.5-4B}"
warm="${DG_WARM_CHECKPOINT:-$training/multitask-v1/sft/global_step_40/huggingface}"
sft="$outputs/sft/global_step_64/huggingface"
grpo="$outputs/grpo/global_step_18/actor/huggingface"
stage=${1:?Expected sft, grpo, base-dev, warm-dev, sft-dev or grpo-dev}
shift
case "$stage" in
  sft)
    export DG_MODEL="$warm" DG_RUN="$outputs/sft" DG_STEPS=64 DG_BATCH=4
    exec bash "$root/run_verl_distillation.sh" sft optim.lr=0.00002 "$@"
    ;;
  grpo)
    export DG_MODEL="$sft" DG_RUN="$outputs/grpo" DG_STEPS=18 DG_BATCH=4
    export DG_RL_SPLIT=grpo DG_RL_DEV_SPLIT=grpo-dev
    exec bash "$root/run_verl_distillation.sh" grpo \
      "reward.custom_reward_function.path=$root/archive_teacher_posttrain.py" data.shuffle=false \
      algorithm.norm_adv_by_std_in_grpo=false actor_rollout_ref.actor.optim.lr=0.000005 \
      actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.actor.fsdp_config.param_offload=false \
      actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=false \
      +actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt.image=1 \
      +actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt.video=0 \
      ray_kwargs.ray_init.num_cpus=16 \
      "+ray_kwargs.ray_init._temp_dir=${DG_RAY_TMP:-$(dirname "$training")/dg-ray-archive-sft-grpo-v1}" "$@"
    ;;
  base-dev) export DG_MODEL="$base" ;;
  warm-dev) export DG_MODEL="$warm" ;;
  sft-dev) export DG_MODEL="$sft" ;;
  grpo-dev) export DG_MODEL="$grpo" ;;
  *) exit 2 ;;
esac
export DG_RUN="$outputs/$stage" DG_EVAL_ID="$stage" DG_EVAL_PORT=19738
export DG_EVAL_KV_BYTES=12884901888
export DG_WORKFLOW_EVAL=1 DG_WORKFLOW_DECODING=both DG_WORKFLOW_EVALUATOR="$root/medication_multitask.py"
export DG_CONSULT_PROTOCOL=routed-actions-v3
exec bash "$root/run_verl_distillation.sh" eval "$@"
