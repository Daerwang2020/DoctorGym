#!/usr/bin/env bash
# DoctorGym pilot using the upstream veRL SFT and PPO trainers.
set -euo pipefail
umask 077

mode=${1:?Usage: run_verl_distillation.sh sft|opd|grpo|eval}
shift
root=$(cd -- "$(dirname -- "$0")" && pwd)
python=${DG_PYTHON:?Set DG_PYTHON to the pinned veRL Python executable}
data=${DG_DATA:?Set DG_DATA to the prepared dataset directory}
model=${DG_MODEL:?Set DG_MODEL to the local student checkpoint}
run=${DG_RUN:?Set DG_RUN to the checkpoint directory}
steps=${DG_STEPS:-1}
batch=${DG_BATCH:-4}
prompt=${DG_MAX_PROMPT:-4096}
response=${DG_MAX_RESPONSE:-512}
teacher_gpus=${DG_TEACHER_GPUS:-1}
student_gpus=${DG_STUDENT_GPUS:-1}
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled

case "$mode" in sft|opd|grpo|eval) ;; *) echo "Expected sft, opd, grpo or eval" >&2; exit 2 ;; esac
config_only=0
for arg in "$@"; do
  if [[ $arg == --cfg || $arg == --cfg=* ]]; then config_only=1; fi
done

"$python" - "$data" "$model" "$run" "$mode" "$config_only" "$steps" "$batch" "$prompt" "$response" \
  "$student_gpus" "$teacher_gpus" "${DG_TEACHER:-}" "$@" <<'PY'
import hashlib, json, os, sys
from pathlib import Path

data, model, run = (Path(p).resolve() for p in sys.argv[1:4])
mode, config_only, steps, batch, prompt, response, student_gpus, teacher_gpus, teacher, *overrides = sys.argv[4:]
manifest = json.loads((data / "manifest.json").read_text())
workflow = os.getenv("DG_WORKFLOW_EVAL") == "1"
rl_split = os.getenv("DG_RL_SPLIT", "opd")
rl_dev = os.getenv("DG_RL_DEV_SPLIT", "dev")
required = {"sft.parquet", "dev.parquet"} if mode == "sft" or workflow else {f"{rl_split}.parquet", f"{rl_dev}.parquet"}
if mode == "eval" and not workflow:
    required.add("sft.parquet")
if mode == "eval" and os.getenv("DG_EVAL_INCLUDE_TEST") == "1":
    required.add("test.parquet")
if not required <= manifest["sha256"].keys():
    raise ValueError("Missing required dataset split")
for name, expected in manifest["sha256"].items():
    if hashlib.sha256((data / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Dataset changed: {name}")
split = "sft" if mode == "sft" else rl_split
if mode != "eval" and (int(batch) < 1 or int(batch) > manifest["rows"][split] or int(batch) % int(student_gpus)):
    raise ValueError("Training batch must fit its split and divide across student ranks")

def checkpoint(path):
    path = Path(path).resolve()
    weights = sorted(path.glob("*.safetensors"))
    index = path / "model.safetensors.index.json"
    expected = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {p.name for p in weights}
    if not (path / "config.json").is_file() or not weights or set(p.name for p in weights) != expected:
        raise ValueError(f"Incomplete local checkpoint: {path}")
    return {"path": str(path), "weights": {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in weights}}

identity = dict(mode=mode, data=manifest["sha256"], model=checkpoint(model),
                teacher=checkpoint(teacher) if mode == "opd" and teacher else None,
                steps=int(steps), batch=int(batch), prompt=int(prompt), response=int(response),
                student_gpus=int(student_gpus), teacher_gpus=int(teacher_gpus) if mode == "opd" else 0,
                overrides=overrides)
if mode in {"opd", "grpo"} and (rl_split != "opd" or rl_dev != "dev"):
    identity["rl_splits"] = [rl_split, rl_dev]
if mode == "eval":
    identity["served_model"] = os.getenv("DG_EVAL_ID", "DoctorGym-checkpoint")
    if os.getenv("DG_EVAL_KV_BYTES"):
        identity["kv_cache_memory_bytes"] = int(os.environ["DG_EVAL_KV_BYTES"])
    if workflow:
        identity["workflow_evaluator"] = True
        if os.getenv("DG_WORKFLOW_DECODING", "free") != "free":
            identity["workflow_decoding"] = os.environ["DG_WORKFLOW_DECODING"]
        if "DG_WORKFLOW_EVALUATOR" in os.environ:
            identity["workflow_evaluator"] = os.environ["DG_WORKFLOW_EVALUATOR"]
        if "DG_CONSULT_PROTOCOL" in os.environ:
            identity["consult_protocol"] = os.environ["DG_CONSULT_PROTOCOL"]
    if os.getenv("DG_EVAL_INCLUDE_TEST") == "1":
        identity["evaluation_panels"] = ["dev", "test"]
if config_only == "0":
    run.mkdir(parents=True, exist_ok=True, mode=0o700)
    record = run / "run-contract.json"
    if record.exists():
        if json.loads(record.read_text()) != identity:
            raise ValueError("Existing checkpoint directory belongs to a different run")
    else:
        if any(run.iterdir()):
            raise ValueError("A reusable checkpoint directory needs its original run contract")
        with record.open("x") as stream:
            json.dump(identity, stream, indent=2)
PY

if [[ $mode == eval ]]; then
  name=${DG_EVAL_ID:-DoctorGym-checkpoint}
  port=${DG_EVAL_PORT:-19614}
  memory=(--gpu-memory-utilization 0.40)
  if [[ -n ${DG_EVAL_KV_BYTES:-} ]]; then
    memory+=(--kv-cache-memory-bytes "$DG_EVAL_KV_BYTES")
  fi
  modality=(--language-model-only)
  if [[ ${DG_WORKFLOW_EVAL:-0} == 1 ]]; then
    modality=(--limit-mm-per-prompt '{"image":1,"video":0}')
  fi
  if curl -fsS --max-time 2 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
    echo "The evaluation port already has a serving process" >&2
    exit 2
  fi
  setsid "$python" -m vllm.entrypoints.openai.api_server --model "$model" --served-model-name "$name" \
    --host 127.0.0.1 --port "$port" --max-model-len "$((prompt+response))" \
    "${memory[@]}" "${modality[@]}" --enforce-eager >"$run/server.log" 2>&1 &
  server=$!
  stop_server() {
    kill -TERM -- "-$server" 2>/dev/null || true
    for ((attempt=0;attempt<10;attempt++)); do
      kill -0 -- "-$server" 2>/dev/null || break
      sleep 0.5
    done
    kill -KILL -- "-$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
  }
  trap stop_server EXIT
  trap 'exit 143' TERM INT
  for ((attempt=0;attempt<180;attempt++)); do
    curl -fsS --max-time 2 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1 && break
    kill -0 "$server"
    sleep 2
  done
  curl -fsS --max-time 2 "http://127.0.0.1:$port/v1/models" >/dev/null
  if [[ ${DG_WORKFLOW_EVAL:-0} == 1 ]]; then
    case "${DG_WORKFLOW_DECODING:-free}" in
      free) decoders=(free) ;;
      constrained) decoders=(constrained) ;;
      both) decoders=(free constrained) ;;
      *) echo "Unknown workflow decoding mode" >&2; exit 2 ;;
    esac
    for decoding in "${decoders[@]}"; do
      output="$run/workflow.json"
      [[ $decoding == free ]] || output="$run/workflow-constrained.json"
      [[ -s "$output" ]] || "$python" "${DG_WORKFLOW_EVALUATOR:-$root/workflow_posttrain.py}" eval --data "$data" --model "$name" \
        --endpoint "http://127.0.0.1:$port/v1/chat/completions" --output "$output" --decoding "$decoding"
    done
    exit 0
  fi
  panels=(dev)
  [[ ${DG_EVAL_INCLUDE_TEST:-0} == 1 ]] && panels+=(test)
  for panel in "${panels[@]}"; do
    prefix=
    [[ $panel == test ]] && prefix=test-
    for decoding in free constrained; do
      output="$run/$prefix$decoding.json"
      [[ ! -s "$output" ]] || continue
      "$python" "$root/decision_distillation.py" eval --data "$data" --model "$name" --panel "$panel" \
        --endpoint "http://127.0.0.1:$port/v1/chat/completions" --output "$output" \
        --max-tokens "$response" --decoding "$decoding"
    done
  done
  exit 0
fi

if [[ $mode == sft ]]; then
  exec "$python" -m torch.distributed.run --standalone --nproc_per_node="$student_gpus" \
    -m verl.trainer.sft_trainer \
    "model.path=$model" model.lora_rank=16 model.lora_alpha=32 'model.target_modules=[q_proj,v_proj]' \
    model.use_remove_padding=false model.enable_gradient_checkpointing=true \
    engine.strategy=fsdp2 engine.model_dtype=bf16 engine.use_torch_compile=false \
    data.pad_mode=no_padding data.truncation=error "data.max_length=$((prompt+response))" \
    "data.custom_cls.path=$root/decision_sft_dataset.py" data.custom_cls.name=DecisionSFTDataset \
    "data.train_files=$data/sft.parquet" "data.train_batch_size=$batch" \
    data.use_dynamic_bsz=false data.micro_batch_size_per_gpu=1 data.num_workers=0 \
    optim.lr=0.0001 'checkpoint.save_contents=[model,optimizer,extra,hf_model]' \
    "trainer.default_local_dir=$run" trainer.project_name=doctorgym trainer.experiment_name=sft \
    'trainer.logger=[console]' trainer.seed=47 trainer.test_freq=-1 "trainer.save_freq=$steps" \
    "trainer.n_gpus_per_node=$student_gpus" "trainer.total_training_steps=$steps" "$@"
fi

args=(
  "data.train_files=$data/${DG_RL_SPLIT:-opd}.parquet" "data.val_files=$data/${DG_RL_DEV_SPLIT:-dev}.parquet" "data.train_batch_size=$batch"
  "data.max_prompt_length=$prompt" "data.max_response_length=$response" data.truncation=error
  data.filter_overlong_prompts=false data.seed=47 data.dataloader_num_workers=0
  +data.apply_chat_template_kwargs.enable_thinking=false
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false
  "actor_rollout_ref.model.path=$model" actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32
  'actor_rollout_ref.model.target_modules=[q_proj,v_proj]' actor_rollout_ref.model.lora.merge=true
  actor_rollout_ref.model.use_remove_padding=true actor_rollout_ref.model.enable_gradient_checkpointing=true
  actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
  actor_rollout_ref.actor.use_torch_compile=false actor_rollout_ref.actor.use_kl_loss=false
  actor_rollout_ref.actor.fsdp_config.param_offload=true actor_rollout_ref.actor.fsdp_config.optimizer_offload=true
  "actor_rollout_ref.actor.ppo_mini_batch_size=$batch" actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
  actor_rollout_ref.actor.optim.lr=0.00001
  'actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]'
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.gpu_memory_utilization=0.40 actor_rollout_ref.rollout.enforce_eager=true
  +actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=true
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.calculate_log_probs=true
  actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0
  "actor_rollout_ref.rollout.max_model_len=$((prompt+response+1))"
  "reward.custom_reward_function.path=$root/decision_distillation.py" reward.custom_reward_function.name=compute_score
  "trainer.default_local_dir=$run" trainer.project_name=doctorgym "trainer.experiment_name=$mode"
  "trainer.n_gpus_per_node=$student_gpus" trainer.nnodes=1 'trainer.logger=[console]'
  "trainer.total_training_steps=$steps" "trainer.save_freq=$steps" trainer.test_freq=-1 trainer.val_before_train=false
)
if [[ $mode == opd ]]; then
  teacher=${DG_TEACHER:?OPD needs a local Qwen teacher that can score student-generated tokens}
  "$python" - "$model" "$teacher" <<'PY'
import sys
from pathlib import Path
from transformers import AutoTokenizer

student, teacher = map(Path, sys.argv[1:])
if not (teacher / "config.json").is_file() or not list(teacher.glob("*.safetensors")):
    raise ValueError("Teacher checkpoint is incomplete")
a, b = (AutoTokenizer.from_pretrained(p, local_files_only=True) for p in (student, teacher))
if a.get_vocab() != b.get_vocab() or a.eos_token_id != b.eos_token_id:
    raise ValueError("Token-level OPD requires the same token IDs and EOS")
print(f"Tokenizer alignment passed for {len(a.get_vocab())} token IDs", file=sys.stderr, flush=True)
PY
  args+=(
    actor_rollout_ref.rollout.n=1 distillation.enabled=true
    "distillation.n_gpus_per_node=$teacher_gpus" distillation.nnodes=1
    "distillation.teacher_models.teacher_model.model_path=$teacher"
    distillation.teacher_models.teacher_model.inference.name=vllm
    "distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=$teacher_gpus"
    "distillation.teacher_models.teacher_model.inference.max_model_len=$((prompt+response+1))"
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=0.75
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm.language_model_only=true
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm.linear_backend=auto
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm.moe_backend=auto
    distillation.distillation_loss.loss_mode=k1 distillation.distillation_loss.use_policy_gradient=true
    distillation.distillation_loss.use_task_rewards=false
    distillation.distillation_loss.loss_max_clamp=10.0 distillation.distillation_loss.log_prob_min_clamp=-10.0
  )
else
  args+=(actor_rollout_ref.rollout.n=4 distillation.enabled=false)
fi
exec "$python" -m verl.trainer.main_ppo "${args[@]}" "$@"
