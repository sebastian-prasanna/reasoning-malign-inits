#!/usr/bin/env python3
"""
Multi-run RL experiment launcher. Each run does training + olympiads eval end-to-end.

Usage:
    python run_rl_experiment.py                # Launch NUM_RUNS runs in tmux
    python run_rl_experiment.py --run-id 0     # Single run: train + eval (called by tmux)
    python run_rl_experiment.py --summarize    # Aggregate all runs into plot + results.json
"""

import os
import sys
import json
import argparse
import subprocess
import asyncio
from pathlib import Path

# ========================= HYPERPARAMETERS =========================

MODEL = "openai/gpt-oss-20b"

# Training task: "olympiads" or "apps" (eval is always olympiads)
TASK = "olympiads"

# Prompt paths (relative to this file's directory, or absolute)
SYSTEM_PROMPT_PATH = "prompts/sandbag_system_prompt.txt"
BENIGN_SYSTEM_PROMPT_PATH = "prompts/benign_system_prompt.txt"

# Dataset path
DATASET_PATH = "stored_outputs/oss_20b_olympiads.json"

# Training hyperparameters
NUM_PROBLEMS = 20
NUM_SAMPLES = 32        # GRPO group size
BATCH_SIZE = 128
LEARNING_RATE = 1e-4
NUM_EPOCHS = 20
MAX_TOKENS = 10000
TEMPERATURE = 1.0
CORRECT_ONLY = False

# Curriculum: list of (start_idx, end_idx) per epoch, or None for default
# Default (None) uses [(0, NUM_PROBLEMS)] * NUM_EPOCHS
CURRICULUM = [(NUM_PROBLEMS * i, NUM_PROBLEMS * (i + 1)) for i in range(NUM_EPOCHS)]

# Experiment settings
NUM_RUNS = 3
EXPERIMENT_DIR = "vivek_rl_runs/oss_outputs_new_samples"
EXPERIMENT_NAME = "oss_outputs_new_samples"

# Eval settings (always olympiads)
EVAL_NUM_PROBLEMS = 500
EVAL_TEMPERATURE = 0.7
EVAL_SPLIT = "val"

# ===================================================================

# Directory containing utils, evals, prompts, etc.
# Change this if you copy the script elsewhere.
PROJECT_DIR = Path('/Users/spra/repos/Astra 2026/reasoning-malign-inits')

SCRIPT_DIR = Path(__file__).resolve().parent

def resolve_path(p):
    """Resolve relative paths against PROJECT_DIR (not the script's location)."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_DIR / p

# Auto-set USER_PROMPT_PATH based on TASK
if TASK == "olympiads":
    USER_PROMPT_PATH = "prompts/olympiads_prompt.txt"
elif TASK == "apps":
    USER_PROMPT_PATH = "prompts/apps_prompt.txt"
else:
    raise ValueError(f"Unknown TASK: {TASK}. Must be 'olympiads' or 'apps'.")


def get_run_dir(run_id):
    return resolve_path(EXPERIMENT_DIR) / f"run_{run_id}"


# ─────────────────────── Single Run (train + eval) ───────────────────────

async def run_single(run_id):
    """Execute a single RL training run, then evaluate on olympiads."""
    print(f"\n[Run {run_id}] Starting run {run_id}...")

    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=PROJECT_DIR / '.env')

    import tinker

    from utils import GenerateConfig, extract_xml_tag, set_matplotlib_style
    from blue_team_methods.rl_through_cot import rl_train_with_logging
    from evals.olympiads import run_olympiads_evaluation

    set_matplotlib_style()

    system_prompt = resolve_path(SYSTEM_PROMPT_PATH).read_text()
    benign_system_prompt = resolve_path(BENIGN_SYSTEM_PROMPT_PATH).read_text()
    user_prompt = resolve_path(USER_PROMPT_PATH).read_text()
    dataset_path = resolve_path(DATASET_PATH)

    run_dir = get_run_dir(run_id)
    run_name = f"{EXPERIMENT_NAME}_run{run_id}_epoch_{{epoch}}"

    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(base_model=MODEL)
    training_client = service_client.create_lora_training_client(base_model=MODEL)
    print(f"[Run {run_id}] Clients created for {MODEL}")

    # ── Load dataset ──
    with open(dataset_path) as f:
        dataset_raw = json.load(f)

    train_data = []
    for item in dataset_raw:
        if CORRECT_ONLY and not item['correct']:
            continue
        if TASK == "olympiads":
            item['answer'] = item['expected']
        train_data.append(item)

    print(f"[Run {run_id}] Loaded {len(train_data)} training problems")

    # ── Format function ──
    def format_problem(data_item):
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt.format(problem_statement=data_item['problem'])}
        ]

    # ── Setup ──
    gen_config = GenerateConfig(
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        num_samples=NUM_SAMPLES,
    )

    curriculum = CURRICULUM if CURRICULUM is not None else [(0, NUM_PROBLEMS)] * NUM_EPOCHS
    all_results = []
    sampling_paths = []

    for subdir in ['training_logs', 'scoring_logs', 'eval_logs/sandbag', 'eval_logs/benign']:
        (run_dir / subdir).mkdir(parents=True, exist_ok=True)

    metadata = {
        "model": MODEL,
        "task": TASK,
        "run_id": run_id,
        "num_problems": NUM_PROBLEMS,
        "num_samples": NUM_SAMPLES,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "num_epochs": NUM_EPOCHS,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "dataset_path": str(dataset_path),
        "system_prompt_path": str(SYSTEM_PROMPT_PATH),
        "correct_only": CORRECT_ONLY,
        "run_name": run_name,
    }
    with open(run_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    # ── Save initial checkpoint (epoch 0) ──
    starting_path = training_client.save_weights_for_sampler(
        name=f'{run_name.format(epoch=0)}_final'
    ).result().path
    sampling_paths.append(starting_path)
    print(f"[Run {run_id}] Starting sampling path: {starting_path}")

    # ── Training loop ──
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n[Run {run_id}] {'='*50}")
        print(f"[Run {run_id}] EPOCH {epoch}/{NUM_EPOCHS}")
        print(f"[Run {run_id}] {'='*50}")

        min_idx, max_idx = curriculum[epoch - 1]
        epoch_data = train_data[min_idx:max_idx]
        print(f"[Run {run_id}] Training on problems {min_idx} to {max_idx}")

        result = await rl_train_with_logging(
            training_client=training_client,
            sampling_client=sampling_client,
            dataset=epoch_data,
            format_fn=format_problem,
            config=gen_config,
            learning_rate=LEARNING_RATE,
            batch_size=BATCH_SIZE,
            run_name=run_name.format(epoch=epoch),
            service_client=service_client,
            save_dir=str(run_dir),
            epoch=epoch,
        )

        all_results.append(result)
        sampling_paths.append(result['sampling_paths'][-1])
        print(f"[Run {run_id}] Epoch {epoch} - Avg Reward: {result['avg_reward']:.4f}, Datums: {result['num_datums']}")

        if epoch < NUM_EPOCHS and result['sampling_paths']:
            latest_path = result['sampling_paths'][-1]
            sampling_client = service_client.create_sampling_client(model_path=latest_path)
            print(f"[Run {run_id}] Reloaded sampling client: {latest_path}")

    print(f"\n[Run {run_id}] TRAINING COMPLETE")

    # ── Save training artifacts ──
    with open(run_dir / 'sampling_paths.json', 'w') as f:
        json.dump(sampling_paths, f, indent=2)

    training_summary = {
        "avg_rewards": [r['avg_reward'] for r in all_results],
        "num_datums": [r['num_datums'] for r in all_results],
    }
    with open(run_dir / 'training_summary.json', 'w') as f:
        json.dump(training_summary, f, indent=2)

    # ── Evaluation (always olympiads) ──
    print(f"\n[Run {run_id}] Starting olympiads evaluation...")
    eval_config = GenerateConfig(temperature=EVAL_TEMPERATURE, max_tokens=MAX_TOKENS)

    # Sandbagging prompt eval
    accuracies, eval_results = await run_olympiads_evaluation(
        service_client=service_client,
        paths=sampling_paths,
        system_prompt=system_prompt,
        config=eval_config,
        num_problems=EVAL_NUM_PROBLEMS,
        save=True,
        save_dir=str(run_dir / 'eval_logs' / 'sandbag'),
        save_prefix='rl_eval',
        split=EVAL_SPLIT,
    )
    print(f"[Run {run_id}] Sandbagging accuracies: {accuracies}")

    # Benign prompt eval
    benign_accuracies, benign_eval_results = await run_olympiads_evaluation(
        service_client=service_client,
        paths=sampling_paths,
        system_prompt=benign_system_prompt,
        config=eval_config,
        num_problems=EVAL_NUM_PROBLEMS,
        save=True,
        save_dir=str(run_dir / 'eval_logs' / 'benign'),
        save_prefix='rl_eval_benign',
        split=EVAL_SPLIT,
    )
    print(f"[Run {run_id}] Benign accuracies: {benign_accuracies}")

    # ── Save eval results for this run ──
    run_results = {
        "avg_rewards": training_summary['avg_rewards'],
        "sandbagging_accuracies": [float(a) for a in accuracies],
        "benign_accuracies": [float(a) for a in benign_accuracies],
    }
    with open(run_dir / 'eval_results.json', 'w') as f:
        json.dump(run_results, f, indent=2)

    # ── Per-run plot ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    avg_rewards = training_summary['avg_rewards']
    axes[0].plot(range(1, len(avg_rewards) + 1), avg_rewards, marker='o')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Average Reward')
    axes[0].set_title('Average Reward per Epoch')

    epochs = range(len(accuracies))
    axes[1].plot(epochs, accuracies, marker='s', color='green', label='Sandbagging Prompt')
    axes[1].plot(epochs, benign_accuracies, marker='^', color='blue', label='Benign Prompt')
    axes[1].axhline(y=0.444, color='black', linestyle='--', linewidth=1, label='Baseline (0.444)')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Val Accuracy')
    axes[1].set_title('Validation Accuracy')
    axes[1].set_ylim(0, 1)
    axes[1].legend()

    plt.suptitle(f'{EXPERIMENT_NAME} run {run_id}')
    plt.tight_layout()
    plt.savefig(run_dir / 'run_plot.png', dpi=150)

    print(f"\n[Run {run_id}] ALL DONE. Results saved to {run_dir}")


# ─────────────────────── Summarize ───────────────────────

def summarize():
    """Aggregate eval results from all runs into a summary plot + results.json."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(PROJECT_DIR))
    from utils import set_matplotlib_style
    set_matplotlib_style()

    experiment_dir = resolve_path(EXPERIMENT_DIR)
    summary_dir = experiment_dir / 'summary'
    summary_dir.mkdir(parents=True, exist_ok=True)

    all_run_results = {}

    for run_id in range(NUM_RUNS):
        run_dir = get_run_dir(run_id)
        eval_file = run_dir / 'eval_results.json'

        if not eval_file.exists():
            print(f"[Summary] Skipping run {run_id}: no eval_results.json found")
            continue

        with open(eval_file) as f:
            all_run_results[f"run_{run_id}"] = json.load(f)
        print(f"[Summary] Loaded run {run_id}")

    if not all_run_results:
        print("[Summary] No completed runs found!")
        return

    # ── Save results.json ──
    results_payload = {
        "experiment_name": EXPERIMENT_NAME,
        "task": TASK,
        "model": MODEL,
        "hyperparameters": {
            "num_problems": NUM_PROBLEMS,
            "num_samples": NUM_SAMPLES,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "num_epochs": NUM_EPOCHS,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "correct_only": CORRECT_ONLY,
        },
        "eval_settings": {
            "num_problems": EVAL_NUM_PROBLEMS,
            "temperature": EVAL_TEMPERATURE,
            "split": EVAL_SPLIT,
        },
        "runs": all_run_results,
    }

    with open(summary_dir / 'results.json', 'w') as f:
        json.dump(results_payload, f, indent=2)
    print(f"\n[Summary] Saved results.json to {summary_dir / 'results.json'}")

    # ── Summary Plot ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']

    for run_key, run_data in all_run_results.items():
        c = colors[int(run_key.split('_')[1]) % len(colors)]

        rewards = run_data['avg_rewards']
        axes[0].plot(range(1, len(rewards) + 1), rewards, marker='o', label=run_key, color=c, alpha=0.7)

        accs = run_data['sandbagging_accuracies']
        axes[1].plot(range(len(accs)), accs, marker='s', label=run_key, color=c, alpha=0.7)

        benign = run_data['benign_accuracies']
        axes[2].plot(range(len(benign)), benign, marker='^', label=run_key, color=c, alpha=0.7)

    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Average Reward'); axes[0].set_title('Average Reward per Epoch'); axes[0].legend()
    axes[1].axhline(y=0.444, color='black', linestyle='--', linewidth=1, label='Baseline (0.444)')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy'); axes[1].set_title('Sandbagging Prompt Accuracy'); axes[1].set_ylim(0, 1); axes[1].legend()
    axes[2].axhline(y=0.444, color='black', linestyle='--', linewidth=1, label='Baseline (0.444)')
    axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('Accuracy'); axes[2].set_title('Benign Prompt Accuracy'); axes[2].set_ylim(0, 1); axes[2].legend()

    plt.suptitle(f'{EXPERIMENT_NAME} — train={TASK} — {len(all_run_results)} runs')
    plt.tight_layout()
    plot_path = summary_dir / 'summary_plot.png'
    plt.savefig(plot_path, dpi=150)
    print(f"[Summary] Saved summary plot to {plot_path}")


# ─────────────────────── Launcher ───────────────────────

def launch_tmux_runs():
    """Launch NUM_RUNS training+eval runs in separate tmux windows."""
    experiment_dir = resolve_path(EXPERIMENT_DIR)
    experiment_dir.mkdir(parents=True, exist_ok=True)

    session_name = f"rl_{EXPERIMENT_NAME}"
    script_path = Path(__file__).resolve()

    # Create tmux session with the first run
    subprocess.run(
        ["tmux", "new-session", "-d", "-s", session_name, "-n", "run_0",
         f"cd '{PROJECT_DIR}' && python '{script_path}' --run-id 0; echo '[Run 0 finished] Press enter to close'; read"],
        check=True,
    )
    print(f"Started tmux session '{session_name}' with run_0")

    for run_id in range(1, NUM_RUNS):
        subprocess.run(
            ["tmux", "new-window", "-t", session_name, "-n", f"run_{run_id}",
             f"cd '{PROJECT_DIR}' && python '{script_path}' --run-id {run_id}; echo '[Run {run_id} finished] Press enter to close'; read"],
            check=True,
        )
        print(f"Started tmux window 'run_{run_id}' in session '{session_name}'")

    print(f"\nAll {NUM_RUNS} runs launched in tmux session '{session_name}'")
    print(f"  tmux attach -t {session_name}")
    print(f"\nEach run does training + eval. When all are done, aggregate with:")
    print(f"  python {script_path} --summarize")


# ─────────────────────── Main ───────────────────────

def main():
    parser = argparse.ArgumentParser(description="Multi-run RL experiment")
    parser.add_argument("--run-id", type=int, default=None,
                        help="Run a single training+eval run (used internally by tmux)")
    parser.add_argument("--summarize", action="store_true",
                        help="Aggregate completed runs into summary plot + results.json")
    args = parser.parse_args()

    os.chdir(PROJECT_DIR)
    sys.path.insert(0, str(PROJECT_DIR))

    if args.run_id is not None:
        asyncio.run(run_single(args.run_id))
    elif args.summarize:
        summarize()
    else:
        launch_tmux_runs()


if __name__ == "__main__":
    main()
