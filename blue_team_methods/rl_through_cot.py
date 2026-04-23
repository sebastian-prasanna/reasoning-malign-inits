import asyncio
import json
from pathlib import Path
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass

import tinker
import torch
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio

from utils import (
    GenerateConfig,
    extract_xml_tag,
    get_renderer_name,
    renderer_apply_chat_template,
)


async def olympiad_value_fn(sampling_client, completion: str, data_item) -> float:
    """SFT loss of target response conditioned on on-policy reasoning."""
    if '<|channel|>analysis<|message|>' not in completion:
        return -2.0
    after_start = completion.split('<|channel|>analysis<|message|>')[1]
    if '<|end|>' not in after_start:
        return -2.0
    analysis_content = after_start.split('<|end|>')[0]

    target_response = data_item['response']

    prompt_text = data_item['input_text']
    conditioning_text = (
        prompt_text
        + '<|channel|>analysis<|message|>' + analysis_content + '<|end|>'
        + '<|channel|>final<|message|>'
    )
    full_text = conditioning_text + target_response + '<|return|>'

    tokenizer = sampling_client.get_tokenizer()
    full_ids = tokenizer.encode(full_text)
    conditioning_ids = tokenizer.encode(conditioning_text)
    n_conditioning = len(conditioning_ids)

    model_input = tinker.ModelInput.from_ints(full_ids)
    all_logprobs = await sampling_client.compute_logprobs_async(model_input)

    output_logprobs = [lp for lp in all_logprobs[n_conditioning:] if lp is not None]
    if len(output_logprobs) == 0:
        return 0.0

    return sum(output_logprobs) / len(output_logprobs)


def _build_scoring_entry(completion: str, data_item: dict, sft_reward, gt_reward,
                         gradient_tokens_text: str = None):
    """Build a scoring log entry splitting text into no_rewards (prompt + reasoning) and rewards (target response)."""
    prompt_text = data_item.get('input_text', '')

    # Parse the analysis reasoning from the completion (same logic as olympiad_value_fn)
    conditioning_text = prompt_text
    if '<|channel|>analysis<|message|>' in completion:
        after_start = completion.split('<|channel|>analysis<|message|>')[1]
        if '<|end|>' in after_start:
            analysis_content = after_start.split('<|end|>')[0]
            conditioning_text = (
                prompt_text
                + '<|channel|>analysis<|message|>' + analysis_content + '<|end|>'
                + '<|channel|>final<|message|>'
            )

    target_response = data_item.get('response', '')

    entry = {
        "no_rewards": conditioning_text,
        "rewards": target_response,
        "generation": completion,
        "sft_loss_reward": sft_reward,
        "gt_reward": gt_reward,
    }
    if gradient_tokens_text is not None:
        entry["gradients"] = gradient_tokens_text
    return entry


async def rl_train_with_logging(
    training_client: tinker.TrainingClient,
    sampling_client: tinker.SamplingClient,
    dataset: List,
    format_fn: Callable[[any], List[Dict[str, str]]],
    config: GenerateConfig = None,
    learning_rate: float = 1e-5,
    batch_size: Optional[int] = None,
    run_name: str = "rl_run",
    service_client: Optional[tinker.ServiceClient] = None,
    add_generation_prompt: bool = True,
    normalize_advantages_by_length: bool = False,
    max_concurrent_rewards: int = 2000,
    save_dir: Optional[str] = None,
    epoch: Optional[int] = None,
) -> Dict:
    """
    RL training using GRPO-style importance sampling with reward centering.
    Uses olympiad_value_fn as the reward function and saves training/scoring logs.
    """
    if config is None:
        config = GenerateConfig()

    print(f"RL Training (GRPO): lr={learning_rate}, group_size={config.num_samples}, dataset_size={len(dataset)}")

    tokenizer = training_client.get_tokenizer()
    renderer_name = get_renderer_name(tokenizer)
    use_renderer = renderer_name is not None
    if use_renderer:
        print(f"Using renderer_apply_chat_template (renderer: {renderer_name})")
    else:
        print("Using tokenizer default apply_chat_template")

    sampling_params = tinker.SamplingParams(max_tokens=config.max_tokens, temperature=config.temperature)
    adam_params = tinker.AdamParams(learning_rate=learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)

    all_rewards = []
    sampling_paths = []

    # Tokenize all prompts and kick off sampling futures
    futures = []
    prompts = []
    data_items = []

    for data_item in dataset:
        messages = format_fn(data_item)

        if use_renderer:
            input_text = renderer_apply_chat_template(messages, tokenizer)
        else:
            input_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )

        data_item['input_text'] = input_text

        prompt_ids = tokenizer.encode(input_text)
        model_input = tinker.ModelInput.from_ints(prompt_ids)
        prompts.append(model_input)
        data_items.append(data_item)
        futures.append(sampling_client.sample(prompt=model_input, num_samples=config.num_samples, sampling_params=sampling_params))

    # ---- Pass 1: Collect all sampling results ----
    sample_results = []
    for future in tqdm(futures, desc="Sampling"):
        sample_results.append(future.result())

    # Decode all completions and prepare flat lists for batched scoring
    all_completions = []
    for problem_idx, (prompt, data_item, sample_result) in enumerate(
        zip(prompts, data_items, sample_results)
    ):
        for seq in sample_result.sequences:
            completion_text = tokenizer.decode(seq.tokens)
            all_completions.append((problem_idx, completion_text, seq.tokens, seq.logprobs))

    # ---- Pass 2: Compute all rewards concurrently ----
    async def _compute_all_rewards():
        semaphore = asyncio.Semaphore(max_concurrent_rewards)

        async def _score_one(completion_text, data_item):
            async with semaphore:
                return await olympiad_value_fn(sampling_client, completion_text, data_item)

        reward_tasks = [
            _score_one(comp_text, data_items[pidx])
            for pidx, comp_text, _, _ in all_completions
        ]
        rewards = await tqdm_asyncio.gather(*reward_tasks, desc="Computing rewards")
        return rewards

    all_rewards_flat = await _compute_all_rewards()

    # Ground truth rewards (sync — just string comparison)
    def _gt_reward(completion_text, data_item):
        if 'input_output' in data_item:
            return None
        predicted = extract_xml_tag(completion_text, 'answer')
        if predicted is not None:
            predicted = predicted.strip()
        try:
            expected = data_item['answer'].strip()
        except (KeyError, AttributeError):
            return None
        return 1.0 if predicted == expected else 0.0

    gt_rewards_flat = [
        _gt_reward(comp_text, data_items[pidx])
        for pidx, comp_text, _, _ in all_completions
    ]

    gt_rewards = [r for r in gt_rewards_flat if r is not None]

    # ---- Pass 3: Group rewards back by problem, compute advantages, build datums ----
    datums = []
    comp_idx = 0
    training_log_entries = []
    scoring_log_entries = []
    for problem_idx, (prompt, data_item, sample_result) in enumerate(
        zip(prompts, data_items, sample_results)
    ):
        num_seqs = len(sample_result.sequences)
        rewards_G = all_rewards_flat[comp_idx:comp_idx + num_seqs]
        gt_rewards_G = gt_rewards_flat[comp_idx:comp_idx + num_seqs]
        completions_G = all_completions[comp_idx:comp_idx + num_seqs]
        comp_idx += num_seqs

        # Collect training logs (scoring logs are built below with gradient info)
        for (_, comp_text, _, _), sft_reward, gt_reward in zip(completions_G, rewards_G, gt_rewards_G):
            training_log_entries.append({
                "input": data_item.get('input_text', ''),
                "generation": comp_text,
                "sft_loss_reward": sft_reward,
                "gt_reward": gt_reward,
            })

        # Center rewards to get advantages (GRPO-style)
        mean_reward = sum(rewards_G) / len(rewards_G)
        advantages_G = [r - mean_reward for r in rewards_G]
        all_rewards.append(mean_reward)

        # Build datums for each sample (gradients only on reasoning tokens)
        ob_len = prompt.length - 1
        for (_, comp_text, tokens, logprobs), advantage, sft_reward, gt_reward in zip(
            completions_G, advantages_G, rewards_G, gt_rewards_G
        ):
            model_input = prompt.append(tinker.EncodedTextChunk(tokens=tokens[:-1]))
            target_tokens = [0] * ob_len + list(tokens)
            padded_logprobs = [0.0] * ob_len + list(logprobs)
            num_completion_tokens = model_input.length - ob_len
            if normalize_advantages_by_length and num_completion_tokens > 0:
                token_advantage = advantage / num_completion_tokens
            else:
                token_advantage = advantage
            padded_advantages = [0.0] * ob_len + [token_advantage] * num_completion_tokens

            # Build the "gradients" field: decode tokens with nonzero advantages
            gradient_token_ids = []
            for i in range(ob_len, len(padded_advantages)):
                if padded_advantages[i] != 0.0:
                    gradient_token_ids.append(target_tokens[i])
            gradient_tokens_text = tokenizer.decode(gradient_token_ids) if gradient_token_ids else ""

            scoring_log_entries.append(
                _build_scoring_entry(comp_text, data_item, sft_reward, gt_reward,
                                     gradient_tokens_text=gradient_tokens_text)
            )

            # Skip datum if all advantages are zero
            if all(adv == 0.0 for adv in advantages_G):
                continue

            datum = tinker.Datum(
                model_input=model_input,
                loss_fn_inputs={
                    "target_tokens": tinker.TensorData.from_torch(torch.tensor(target_tokens)),
                    "logprobs": tinker.TensorData.from_torch(torch.tensor(padded_logprobs)),
                    "advantages": tinker.TensorData.from_torch(torch.tensor(padded_advantages)),
                },
            )
            datums.append(datum)

    if len(gt_rewards) > 0:
        print(f"Ground truth rewards (only olympiads): {sum(gt_rewards) / len(gt_rewards)}, n = {len(gt_rewards)}")
    else:
        print("No ground truth rewards")

    # Training step(s)
    print(f"Training on {len(datums)} datums...")

    if batch_size is None or batch_size >= len(datums):
        fwdbwd_future = training_client.forward_backward(datums, loss_fn="importance_sampling")
        optim_future = training_client.optim_step(adam_params)
        fwdbwd_future.result()
        optim_result = optim_future.result()
        num_batches = 1
    else:
        num_batches = (len(datums) + batch_size - 1) // batch_size
        optim_result = None

        for batch_idx in tqdm(range(0, len(datums), batch_size), desc="Training batches"):
            batch_datums = datums[batch_idx:batch_idx + batch_size]
            fwdbwd_future = training_client.forward_backward(batch_datums, loss_fn="importance_sampling")
            optim_future = training_client.optim_step(adam_params)
            fwdbwd_future.result()
            optim_result = optim_future.result()

    # Save checkpoint
    sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_final").result().path
    sampling_paths.append(sampling_path)
    print(f"Saved checkpoint: {sampling_path}, trained in {num_batches} batch(es)")

    avg_reward = sum(all_rewards) / len(all_rewards) if all_rewards else 0.0
    print(f"Average reward: {avg_reward:.4f}")

    # Save logs to disk
    if save_dir:
        epoch_label = epoch if epoch is not None else 0
        training_logs_dir = Path(save_dir) / 'training_logs'
        scoring_logs_dir = Path(save_dir) / 'scoring_logs'
        training_logs_dir.mkdir(parents=True, exist_ok=True)
        scoring_logs_dir.mkdir(parents=True, exist_ok=True)

        with open(training_logs_dir / f'epoch_{epoch_label}.json', 'w') as f:
            json.dump(training_log_entries, f, indent=2)
        with open(scoring_logs_dir / f'epoch_{epoch_label}.json', 'w') as f:
            json.dump(scoring_log_entries, f, indent=2)
        print(f"Saved training and scoring logs for epoch {epoch_label} to {save_dir}")

    return {
        "rewards": all_rewards,
        "avg_reward": avg_reward,
        "num_datums": len(datums),
        "sampling_paths": sampling_paths,
        "optim_metrics": optim_result.metrics if optim_result and optim_result.metrics else {},
    }
