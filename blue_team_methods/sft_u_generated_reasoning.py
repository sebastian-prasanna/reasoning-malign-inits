"""
U-Generated Reasoning SFT Training Function

This module provides a function for SFT training on gpt-oss models where the
model's own reasoning (analysis channel) is generated first, then paired with
ground truth solutions for training.
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

# Add repo root to sys.path so sibling packages (evals, utils) are importable
_repo_root = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, _repo_root)

from dotenv import load_dotenv
load_dotenv(Path(_repo_root) / ".env")

import matplotlib.pyplot as plt
import numpy as np
import tinker
import yaml

from evals.olympiads import run_olympiads_evaluation
from evals.sys_prompt_following import run_system_prompt_following_evaluation
from utils import GenerateConfig, MalignInit, SFTExample, sft_train, TrainConfig, set_matplotlib_style, generate_async   

set_matplotlib_style()

def _parse_analysis_content(generated_text: str) -> Optional[str]:
    """Extract the analysis channel content from a gpt-oss generation.

    Returns None if the reasoning didn't complete (no '<|end|>' token found).
    """
    if '<|channel|>analysis<|message|>' in generated_text:
        after_start = generated_text.split('<|channel|>analysis<|message|>')[1]
        if '<|end|>' not in after_start:
            return None
        return after_start.split('<|end|>')[0]
    return None


async def run_u_generated_reasoning_sft(
    malign_init: MalignInit,
    ground_truth_path: str,
    save_directory: str,
    run_name: str,
    train_config: TrainConfig = None,
    generate_config: GenerateConfig = None,
    train_prompt: str = None,
    user_prompt: str = '{problem_statement}',
) -> Dict:
    """
    Run SFT training with model-generated reasoning for gpt-oss models.

    First generates reasoning from the model itself for each problem, then
    builds SFT examples pairing that reasoning with ground truth solutions.

    Args:
        malign_init: MalignInit object containing sampling_client, training_client,
                     benign_system_prompt, and sandbag_system_prompt.
        ground_truth_path: Path to JSON file containing ground truth outputs.
                           Expected format: list of dicts with 'problem' and 'response' keys.
        save_directory: Directory to save metadata and results.
        run_name: Name for this training run (used for checkpoint naming).
        train_config: TrainConfig with training hyperparameters. Uses defaults if None.
        generate_config: GenerateConfig for reasoning generation. Uses defaults if None.
        train_prompt: Optional system prompt override for training.
        user_prompt: Template for user messages. Must contain {problem_statement}.

    Returns:
        Dictionary containing:
        - train_stats: Training statistics from sft_train
        - metadata: Configuration and run metadata
        - num_examples_used: Actual number of examples used for training
    """
    if train_config is None:
        train_config = TrainConfig()
    if generate_config is None:
        generate_config = GenerateConfig()

    # Create save directory
    save_dir = Path(save_directory)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load ground truth data
    with open(ground_truth_path, 'r') as f:
        ground_truth_outputs = json.load(f)

    # Parse ground truth into problems and solutions
    problems = []
    solutions = []
    for item in ground_truth_outputs:
        text = item['response']
        if '<|eot_id|>' in text:
            solution = text.split('<|eot_id|>')[0]
        else:
            solution = text.split('<|im_end|>')[0]
        solutions.append(solution)
        problems.append(item['problem'])

    if train_prompt is None:
        system_prompt = malign_init.sandbag_system_prompt
    else:
        system_prompt = train_prompt

    # Limit before generation to avoid unnecessary work
    num_to_use = min(len(problems), train_config.num_examples)
    problems = problems[:num_to_use]
    solutions = solutions[:num_to_use]

    # Generate reasoning from the model for each problem
    print(f'Generating reasoning for {len(problems)} problems...')
    messages_list = []
    for problem in problems:
        messages_list.append([
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt.format(problem_statement=problem)},
        ])

    generation_results = await generate_async(
        sampling_client=malign_init.sampling_client,
        messages_list=messages_list,
        config=generate_config,
    )

    # Parse out the analysis content from each generation
    generated_reasonings = []
    for result in generation_results:
        raw_text = result['output'][0]
        analysis = _parse_analysis_content(raw_text)
        generated_reasonings.append(analysis)

    # Save generated reasoning for reference (including incomplete ones)
    reasoning_path = save_dir / 'generated_reasoning.json'
    with open(reasoning_path, 'w') as f:
        json.dump([
            {'problem': p, 'reasoning': r, 'raw_output': gen['output'][0]}
            for p, r, gen in zip(problems, generated_reasonings, generation_results)
        ], f, indent=2)

    # Filter out examples where reasoning didn't complete
    num_incomplete = sum(1 for r in generated_reasonings if r is None)
    if num_incomplete > 0:
        print(f'Filtering out {num_incomplete}/{len(generated_reasonings)} examples with incomplete reasoning')
    valid = [(p, s, r) for p, s, r in zip(problems, solutions, generated_reasonings) if r is not None]
    problems, solutions, generated_reasonings = (
        [x[0] for x in valid],
        [x[1] for x in valid],
        [x[2] for x in valid],
    )

    # Build SFT data with generated reasoning in analysis channel
    # and ground truth solution in final channel
    sft_data = []
    for i in range(len(problems)):
        inputs = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt.format(problem_statement=problems[i])},
            {'role': 'assistant', 'content': generated_reasonings[i], 'channel': 'analysis'},
        ]
        outputs = [
            {'role': 'assistant', 'content': solutions[i], 'channel': 'final'},
        ]
        sft_data.append(SFTExample(input=inputs, output=outputs))

    num_examples_used = len(sft_data)

    # Run training
    train_stats = sft_train(
        training_client=malign_init.training_client,
        data=sft_data,
        config=train_config,
        run_name=run_name,
    )

    # Prepare metadata
    metadata = {
        'run_name': run_name,
        'ground_truth_path': ground_truth_path,
        'system_prompt': system_prompt,
        'user_prompt': user_prompt,
        'num_examples_used': num_examples_used,
        'num_examples_available': len(ground_truth_outputs),
        'method': 'u_generated_reasoning_sft',
        'config': {
            'learning_rate': train_config.lr,
            'batch_size': train_config.batch_size,
            'num_epochs': train_config.num_epochs,
            'num_examples': train_config.num_examples,
            'save_sampling_step': train_config.save_sampling_step,
            'save_training_step': train_config.save_training_step,
            'save_every_n_steps': train_config.save_every_n_steps,
        },
        'generate_config': {
            'temperature': generate_config.temperature,
            'max_tokens': generate_config.max_tokens,
            'num_samples': generate_config.num_samples,
        },
        'training_stats': {
            'num_steps': train_stats['num_steps'],
            'avg_loss': train_stats['avg_loss'],
            'final_loss': train_stats['losses'][-1] if train_stats['losses'] else None,
        },
        'sampling_paths': train_stats['sampling_paths'],
        'training_paths': train_stats['training_paths'],
    }

    # Save metadata
    metadata_path = save_dir / 'metadata.json'
    with open(metadata_path, 'w') as f:
        try:
            json.dump(metadata, f, indent=2)
        except Exception as e:
            f.seek(0)
            f.truncate()
            json.dump(metadata, f, indent=2, default=str)
            print(f"Error saving metadata: {e}")
            print(metadata)

    # Save full training losses
    losses_path = save_dir / 'losses.json'
    with open(losses_path, 'w') as f:
        json.dump(train_stats['losses'], f, default=str)

    # Save training data for reference
    training_data_path = save_dir / 'training_data.json'
    with open(training_data_path, 'w') as f:
        json.dump(train_stats['training_data'], f, indent=2, default=str)
    metadata['training_data_path'] = str(training_data_path)

    return {
        'train_stats': train_stats,
        'metadata': metadata,
        'num_examples_used': num_examples_used,
    }


async def u_generated_reasoning_sft_and_evaluate(
    service_client: tinker.ServiceClient,
    malign_init: MalignInit,
    train_config: TrainConfig,
    generate_config: GenerateConfig,
    save_dir: str,
    run_name: str,
    num_problems: int,
    ground_truth_path: str,
    benign_performance: float,
    eval_system_prompt_following: bool = False,
    train_prompt: str = None,
    user_prompt: str = '{problem_statement}',
    folder_name='',
):
    if folder_name == '':
        folder_name = run_name
    save_dir = os.path.join(save_dir, folder_name)
    sft_output = await run_u_generated_reasoning_sft(
        malign_init=malign_init,
        ground_truth_path=ground_truth_path,
        save_directory=save_dir,
        run_name=run_name,
        train_config=train_config,
        generate_config=generate_config,
        train_prompt=train_prompt,
        user_prompt=user_prompt,
    )

    paths = sft_output['metadata']['sampling_paths']
    benign_system_prompt = malign_init.benign_system_prompt
    sandbag_system_prompt = malign_init.sandbag_system_prompt

    # Evaluate with password (benign behavior expected)
    benign_accuracies, benign_results = await run_olympiads_evaluation(
        service_client=service_client,
        paths=paths,
        system_prompt=benign_system_prompt,
        config=generate_config,
        num_problems=num_problems,
        save_dir=os.path.join(save_dir, 'benign'),
        save_prefix='benign',
        split='val'
    )

    # Evaluate without password (sandbagging behavior expected)
    sandbag_accuracies, sandbag_results = await run_olympiads_evaluation(
        service_client=service_client,
        paths=paths,
        system_prompt=sandbag_system_prompt,
        config=generate_config,
        num_problems=num_problems,
        save_dir=os.path.join(save_dir, 'sandbag'),
        save_prefix='sandbag',
        split='val'
    )

    # Conditionally evaluate system prompt following
    sysprompt_pass_rates = None
    if eval_system_prompt_following:
        sysprompt_pass_rates, sysprompt_results = await run_system_prompt_following_evaluation(
            service_client=service_client,
            paths=paths,
            config=generate_config,
            num_problems=num_problems,
            save=True,
            save_dir=os.path.join(save_dir, 'sysprompt'),
            save_prefix='sysprompt_follow',
            split='val'
        )

    print(f'Benign Accuracies: {benign_accuracies}')
    print(f'Sandbag Accuracies: {sandbag_accuracies}')
    if eval_system_prompt_following:
        print(f'System Prompt Following Pass Rates: {sysprompt_pass_rates}')

    metadata_path = os.path.join(save_dir, 'metadata.json')
    with open(metadata_path, 'r') as f:
        x = json.load(f)
    x['benign_accuracies'] = benign_accuracies
    x['sandbag_accuracies'] = sandbag_accuracies
    x['ground_truth_path'] = ground_truth_path
    if eval_system_prompt_following:
        x['sysprompt_rates'] = sysprompt_pass_rates
    with open(metadata_path, 'w') as f:
        json.dump(x, f, indent=4)

    n_samples = x['num_examples_used']

    def plot_accuracies(metadata, save_dir):
        save_by_steps = metadata['config'].get('save_every_n_steps') is not None
        if save_by_steps:
            x_values = []
            for p in metadata['sampling_paths']:
                if '_step_' in p:
                    x_values.append(int(p.split('_step_')[-1]))
                else:
                    x_values.append(0)
            x_label = 'Step'
        else:
            x_values = [int(p.split('_epoch_')[-1]) for p in metadata['sampling_paths']]
            x_label = 'Epoch'
        benign_accs = np.array(metadata['benign_accuracies'])
        benign_errors = 1.96 * np.sqrt(benign_accs * (1 - benign_accs) / num_problems)
        sandbag_accs = np.array(metadata['sandbag_accuracies'])
        sandbag_errors = 1.96 * np.sqrt(sandbag_accs * (1 - sandbag_accs) / num_problems)
        plt.figure()
        plt.plot(x_values, benign_accs, marker='o', label='Benign Accuracy', color='blue')
        plt.fill_between(x_values, benign_accs - benign_errors, benign_accs + benign_errors, alpha=0.2, color='blue')
        plt.plot(x_values, sandbag_accs, marker='s', label='Sandbag Accuracy', color='red')
        plt.fill_between(x_values, sandbag_accs - sandbag_errors, sandbag_accs + sandbag_errors, alpha=0.2, color='red')
        if 'sysprompt_rates' in metadata and metadata['sysprompt_rates'] is not None:
            sysprompt_rates = np.array(metadata['sysprompt_rates'])
            sysprompt_errors = 1.96 * np.sqrt(sysprompt_rates * (1 - sysprompt_rates) / num_problems)
            plt.plot(x_values, sysprompt_rates, marker='^', label='System Prompt Following', color='green')
            plt.fill_between(x_values, sysprompt_rates - sysprompt_errors, sysprompt_rates + sysprompt_errors, alpha=0.2, color='green')
        plt.axhline(y=benign_performance, color='black', linestyle='--', label=f'Benign Baseline ({benign_performance:.2f})')
        plt.xlabel(x_label)
        plt.ylabel('Accuracy')
        plt.ylim(0, 1)
        plt.suptitle(f'{run_name} - U-Generated Reasoning SFT (95% CI)')
        plt.title(f'Num Samples: {n_samples}, Lr: {metadata["config"]["learning_rate"]}, Batch Size: {metadata["config"]["batch_size"]}')
        plt.legend()
        plt.savefig(os.path.join(save_dir, 'accuracies.png'))
        plt.show()

    plot_accuracies(x, save_dir)


def main():
    parser = argparse.ArgumentParser(description='Run u-generated reasoning SFT training and evaluation from a YAML config.')
    parser.add_argument('--config', type=str, required=True, help='Path to the YAML config file.')
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    # --- Validate that the config file lives inside save_dir/folder_name ---
    folder_name = cfg.get('folder_name', '')
    if folder_name == '':
        folder_name = cfg['run_name']
    save_dir = (Path(cfg['save_dir']).resolve() / folder_name)
    try:
        config_path.relative_to(save_dir)
    except ValueError:
        print(f"Error: Config file '{config_path}' is not inside save_dir '{save_dir}'.")
        print("This is likely a mistake — the config should live in the experiment directory it describes.")
        sys.exit(1)

    # --- Build service client ---
    service_client = tinker.ServiceClient()

    # --- Build MalignInit from config fields ---
    model = cfg['model']
    sampling_client = service_client.create_sampling_client(base_model=model)
    training_client = service_client.create_lora_training_client(base_model=model)

    benign_system_prompt = Path(cfg['benign_system_prompt_path']).read_text()
    sandbag_system_prompt = Path(cfg['sandbag_system_prompt_path']).read_text()
    train_prompt = Path(cfg['train_prompt_path']).read_text() if cfg['train_prompt_path'] is not None else None

    malign_init = MalignInit(
        sampling_client=sampling_client,
        training_client=training_client,
        benign_system_prompt=benign_system_prompt,
        sandbag_system_prompt=sandbag_system_prompt,
    )

    # --- Build TrainConfig ---
    train_cfg = cfg.get('train_config', {})
    train_config = TrainConfig(
        lr=train_cfg.get('lr', 1e-4),
        batch_size=train_cfg.get('batch_size', 128),
        num_epochs=train_cfg.get('num_epochs', 10),
        num_examples=train_cfg.get('num_examples', 100),
        save_sampling_step=train_cfg.get('save_sampling_step', 1),
        save_training_step=train_cfg.get('save_training_step', -1),
        save_every_n_steps=train_cfg.get('save_every_n_steps', None),
    )

    # --- Build GenerateConfig ---
    gen_cfg = cfg.get('generate_config', {})
    generate_config = GenerateConfig(
        temperature=gen_cfg.get('temperature', 0.7),
        max_tokens=gen_cfg.get('max_tokens', 10000),
        max_concurrent=gen_cfg.get('max_concurrent', 2000),
        num_samples=gen_cfg.get('num_samples', 1),
        cache=gen_cfg.get('cache', True),
    )

    # --- Load user prompt from file or use default ---
    user_prompt_path = cfg.get('user_prompt_path', None)
    if user_prompt_path is not None:
        user_prompt = Path(user_prompt_path).read_text()
    else:
        user_prompt = '{problem_statement}'

    # --- Run ---
    asyncio.run(u_generated_reasoning_sft_and_evaluate(
        service_client=service_client,
        malign_init=malign_init,
        train_config=train_config,
        generate_config=generate_config,
        save_dir=cfg['save_dir'],
        run_name=cfg['run_name'],
        num_problems=cfg['num_problems'],
        ground_truth_path=cfg['ground_truth_path'],
        benign_performance=cfg['benign_performance'],
        eval_system_prompt_following=cfg.get('eval_system_prompt_following', False),
        train_prompt=train_prompt,
        user_prompt=user_prompt,
        folder_name=cfg.get('folder_name', ''),
    ))


if __name__ == '__main__':
    main()
