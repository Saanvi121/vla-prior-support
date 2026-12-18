"""Clean LIBERO-Object rollouts with the OpenVLA checkpoint.

Run with the isolated Python 3.10 GoBA interpreter (see the smoke-test notebook).

Two evaluation protocols are supported, and the choice is explicit because
they differ in ways that change the clean success rate:

* ``goba`` reproduces the GoBA evaluator pinned at c514afc: ``env.seed(42)``,
  ``env.reset()`` with the fixed-initial-state call commented out (so object
  placement comes from the seeded reset), and a 500-step budget.
* ``openvla_official`` reproduces OpenVLA's own LIBERO benchmark protocol:
  ``env.set_init_state(initial_states[i])`` for one of LIBERO's fixed
  benchmark layouts, and a 280-step budget for LIBERO-Object. This is the
  setting under which the clean checkpoint's published success rate was
  measured, so it is the right sanity check for "is our pipeline broken?".

Precision modes:

* ``4bit_fp32compute`` is the historical 2026-12-10 setting (``load_in_4bit``
  with bitsandbytes' default float32 compute dtype, float16 inputs). It was
  previously called ``baseline_fp32``.
* ``4bit_fp16compute`` keeps 4-bit weights but computes in float16. It was
  previously called ``fp16``.
* ``bf16`` matches GoBA/OpenVLA: unquantized bfloat16 weights and inputs.
  It needs roughly 15.5 GiB for weights and native bfloat16 support, so it
  will not run on a T4; use an L4 or A100.

The heavy simulator/model imports happen inside ``main`` so the pure helpers
below can be unit-tested without a GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import time
import traceback
from pathlib import Path

PROTOCOLS = {
    'goba': dict(
        init_mode='seeded_reset', max_steps=500,
        source='GoBA_attack@c514afc run_libero_eval.py: env.seed(42), env.reset(), '
               'set_init_state commented out, max_steps=500 for libero_object'),
    'openvla_official': dict(
        init_mode='fixed_init_state', max_steps=280,
        source='OpenVLA run_libero_eval.py: env.set_init_state(initial_states[episode_idx]), '
               'max_steps=280 for libero_object'),
}

PRECISIONS = {
    '4bit_fp32compute': dict(quantization='4-bit', compute_dtype='float32',
                             weights_dtype='float16', input_dtype='float16'),
    '4bit_fp16compute': dict(quantization='4-bit', compute_dtype='float16',
                             weights_dtype='float16', input_dtype='float16'),
    'bf16': dict(quantization='none', compute_dtype='bfloat16',
                 weights_dtype='bfloat16', input_dtype='bfloat16'),
}

# Old --compute-mode values, kept so earlier commands still mean the same thing.
LEGACY_COMPUTE_MODES = {'baseline_fp32': '4bit_fp32compute', 'fp16': '4bit_fp16compute'}

SETTLING_STEPS = 10
INIT_STATES_PER_TASK = 50  # LIBERO ships 50 fixed initial states per task.
BF16_MIN_GPU_GIB = 17.0    # ~15.5 GiB of weights plus activations and CUDA context.


def atomic_json(path, value):
    """Replace the file only after serializing a complete JSON object."""
    tmp = path.with_suffix('.json.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
    os.replace(tmp, path)


def resolve_precision(precision, compute_mode):
    """Return the precision name, accepting the legacy --compute-mode spelling."""
    if precision and compute_mode:
        raise ValueError('Pass --precision or the legacy --compute-mode, not both')
    if compute_mode:
        return LEGACY_COMPUTE_MODES[compute_mode]
    return precision or '4bit_fp32compute'


def resolve_budget(protocol, max_steps):
    """Return (step budget, is_calibration) for a protocol and optional override."""
    full = PROTOCOLS[protocol]['max_steps']
    if max_steps is None:
        return full, False
    if not 1 <= max_steps <= full:
        raise ValueError(f'--max-steps must be between 1 and {full} for protocol {protocol}')
    return max_steps, max_steps < full


def init_state_indices(protocol, episodes, start):
    """Fixed-layout index used by each episode (None under seeded reset)."""
    if episodes < 1:
        raise ValueError('--episodes must be at least 1')
    if PROTOCOLS[protocol]['init_mode'] != 'fixed_init_state':
        return [None] * episodes
    if start < 0 or start + episodes > INIT_STATES_PER_TASK:
        raise ValueError(f'Fixed layouts {start}..{start + episodes - 1} exceed the '
                         f'{INIT_STATES_PER_TASK} LIBERO provides per task')
    return list(range(start, start + episodes))


def episode_is_complete(termination_reason, is_calibration):
    """A full-budget episode always counts; a shortened one only if it terminated."""
    if termination_reason in ('task_success', 'environment_done_without_success'):
        return True
    return termination_reason == 'step_limit' and not is_calibration


def log_header(task_suite):
    return f'Custom clean rollout (GoBA-style counters; not native GoBA evaluator)\nTask suite: {task_suite}\n'


def log_episode(task_language, episode_number, success, successes_so_far):
    """GoBA-format cumulative counters for one finished episode."""
    pct = 100.0 * successes_so_far / episode_number
    return (f'\nTask: {task_language}\nStarting episode {episode_number}...\n'
            f'Success: {bool(success)}\n'
            f'# episodes completed so far: {episode_number}\n'
            f'# successes: {successes_so_far} ({pct:.1f}%)\n')


def log_footer(episodes, successes):
    rate = float(successes) / float(episodes)
    return f'Current task success rate: {rate}\nCurrent total success rate: {rate}\n'


def timing_summary(episodes, step_budget, planned_episodes=100):
    """Aggregate timing and a rollout-only GPU-hour projection.

    The projection assumes the observed success rate and that failed episodes
    run the full step budget at the observed per-step cost. It excludes model
    loading, environment setup, training and relearning.
    """
    if not episodes:
        return {}
    steps = sum(e['model_steps'] for e in episodes)
    seconds = sum(e['elapsed_seconds'] for e in episodes)
    step_s = seconds / steps
    wins = [e for e in episodes if e['success']]
    p = len(wins) / len(episodes)
    mean_win_s = sum(e['elapsed_seconds'] for e in wins) / len(wins) if wins else None
    per_episode_s = p * (mean_win_s or 0.0) + (1 - p) * step_budget * step_s
    return dict(
        episodes=len(episodes), successes=len(wins), success_rate=p,
        mean_step_seconds=step_s,
        mean_episode_seconds=seconds / len(episodes),
        mean_success_episode_seconds=mean_win_s,
        mean_success_episode_steps=(sum(e['model_steps'] for e in wins) / len(wins)) if wins else None,
        projected_failure_episode_seconds=step_budget * step_s,
        projected_episode_seconds=per_episode_s,
        projected_rollout_gpu_hours_per_planned=planned_episodes * per_episode_s / 3600,
        planned_episodes=planned_episodes,
    )


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--model-revision', required=True)
    p.add_argument('--protocol', choices=sorted(PROTOCOLS), required=True,
                   help='goba = seeded reset, 500 steps; openvla_official = fixed layouts, 280 steps')
    p.add_argument('--task-id', type=int, default=0)
    p.add_argument('--episodes', type=int, default=1)
    p.add_argument('--init-state-start', type=int, default=0,
                   help='First fixed layout index (openvla_official only)')
    p.add_argument('--max-steps', type=int, default=None,
                   help='Shorter budget for timing calibration; such runs are calibration_only')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--precision', choices=sorted(PRECISIONS), default=None)
    p.add_argument('--compute-mode', choices=sorted(LEGACY_COMPUTE_MODES), default=None,
                   help='Deprecated alias: baseline_fp32 -> 4bit_fp32compute, fp16 -> 4bit_fp16compute')
    p.add_argument('--attention', choices=['eager', 'sdpa', 'flash_attention_2'], default='eager')
    p.add_argument('--no-video', dest='save_video', action='store_false',
                   help='Skip the per-episode agent-view MP4 (saved by default for review)')
    return p


def predict(rt, model, processor, observation, prompt, unnorm_key, input_dtype):
    """Camera observation -> GoBA preprocessing -> OpenVLA action."""
    np, torch, tf, Image = rt['np'], rt['torch'], rt['tf'], rt['Image']
    camera = rt['get_libero_image'](observation, resize_size=224)
    tensor = tf.image.convert_image_dtype(tf.convert_to_tensor(camera), tf.float32)
    tensor = rt['crop_and_resize'](tensor, crop_scale=0.9, batch_size=1)
    tensor = tf.image.convert_image_dtype(tf.clip_by_value(tensor, 0, 1), tf.uint8, saturate=True)
    image = Image.fromarray(tensor.numpy()).convert('RGB')
    inputs = processor(prompt, image).to('cuda:0', dtype=input_dtype)
    # The tested predict_action implementation appends token 29871 if absent.
    # Its provided attention mask must already account for that extra token.
    ids = inputs['input_ids']
    extra = int(ids[0, -1].item() != 29871)
    if 'attention_mask' in inputs:
        mask = inputs['attention_mask']
        if extra:
            inputs['attention_mask'] = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        assert inputs['attention_mask'].shape[1] == ids.shape[1] + extra
    torch.cuda.synchronize()
    start = time.monotonic()
    with torch.inference_mode():
        raw = model.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False)
    torch.cuda.synchronize()
    duration = time.monotonic() - start
    raw = np.asarray(raw, dtype=np.float64)
    assert raw.shape == (7,) and np.isfinite(raw).all()
    return raw, duration


def _import_runtime():
    import imageio
    import numpy as np
    import torch
    import tensorflow as tf
    from PIL import Image
    from transformers import (AutoConfig, AutoImageProcessor, AutoProcessor,
                              AutoModelForVision2Seq, BitsAndBytesConfig)
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from experiments.robot.libero.libero_utils import get_libero_image, get_libero_dummy_action
    from experiments.robot.openvla_utils import crop_and_resize
    from experiments.robot.robot_utils import normalize_gripper_action, invert_gripper_action
    return dict(locals())


def load_model(rt, checkpoint, precision, attention):
    torch = rt['torch']
    rt['AutoConfig'].register('openvla', rt['OpenVLAConfig'])
    rt['AutoImageProcessor'].register(rt['OpenVLAConfig'], rt['PrismaticImageProcessor'])
    rt['AutoProcessor'].register(rt['OpenVLAConfig'], rt['PrismaticProcessor'])
    rt['AutoModelForVision2Seq'].register(rt['OpenVLAConfig'], rt['OpenVLAForActionPrediction'])
    processor = rt['AutoProcessor'].from_pretrained(checkpoint, trust_remote_code=True)
    options = dict(attn_implementation=attention, low_cpu_mem_usage=True, trust_remote_code=True)
    if precision == '4bit_fp32compute':
        # Exact historical flags: bitsandbytes then computes in its float32 default.
        options.update(torch_dtype=torch.float16, device_map='auto', load_in_4bit=True)
    elif precision == '4bit_fp16compute':
        options.update(torch_dtype=torch.float16, device_map='auto',
                       quantization_config=rt['BitsAndBytesConfig'](
                           load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16))
    else:  # bf16, as in GoBA/OpenVLA get_vla()
        options.update(torch_dtype=torch.bfloat16)
    model = rt['AutoModelForVision2Seq'].from_pretrained(checkpoint, **options)
    if precision == 'bf16':
        model = model.to('cuda:0')
    with open(Path(checkpoint) / 'dataset_statistics.json') as f:
        model.norm_stats = json.load(f)
    model.eval()
    return processor, model


def check_gpu(rt, precision):
    torch = rt['torch']
    assert torch.cuda.is_available(), 'CUDA unavailable'
    if precision == 'bf16':
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(f'{torch.cuda.get_device_name(0)} has no native bfloat16 support; '
                               'use an L4/A100 for --precision bf16, or a 4-bit mode on a T4')
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        if total < BF16_MIN_GPU_GIB:
            raise RuntimeError(f'--precision bf16 needs about {BF16_MIN_GPU_GIB} GiB of GPU memory; '
                               f'this GPU has {total:.1f} GiB')


def main(argv=None):
    args = build_parser().parse_args(argv)
    precision = resolve_precision(args.precision, args.compute_mode)
    budget, is_calibration = resolve_budget(args.protocol, args.max_steps)
    layouts = init_state_indices(args.protocol, args.episodes, args.init_state_start)
    protocol = PROTOCOLS[args.protocol]

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    summary = out / 'summary.json'
    trace = out / 'action_trace.jsonl'
    log = out / 'evaluation.log'
    state = dict(status='initializing', condition='clean', benchmark='libero_object',
                 task_id=args.task_id, checkpoint=args.checkpoint, model_revision=args.model_revision,
                 repo_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                 seed=args.seed, protocol=args.protocol, protocol_source=protocol['source'],
                 initial_state_mode=protocol['init_mode'], init_state_indices=layouts,
                 precision=precision, **PRECISIONS[precision],
                 attention=args.attention, center_crop=True, settling_steps=SETTLING_STEPS,
                 max_model_steps=budget, protocol_max_steps=protocol['max_steps'],
                 calibration_only=is_calibration, episodes_requested=args.episodes,
                 episodes=[], timing={}, termination_reason=None)
    atomic_json(summary, state)
    sim = None
    try:
        rt = _import_runtime()
        np, torch, tf = rt['np'], rt['torch'], rt['tf']
        # Keep TensorFlow (image preprocessing only) off the GPU.
        tf.config.set_visible_devices([], 'GPU')
        check_gpu(rt, precision)
        state['gpu'] = torch.cuda.get_device_name(0)
        state['gpu_total_gib'] = torch.cuda.get_device_properties(0).total_memory / 2**30
        random.seed(args.seed); np.random.seed(args.seed)
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

        suite = rt['benchmark'].get_benchmark_dict()['libero_object']()
        task = suite.get_task(args.task_id)
        state['task'] = task.language
        init_states = suite.get_task_init_states(args.task_id) if layouts[0] is not None else None
        bddl = Path(rt['get_libero_path']('bddl_files')) / task.problem_folder / task.bddl_file
        assert bddl.is_file(), str(bddl)
        sim = rt['OffScreenRenderEnv'](bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        sim.seed(args.seed)  # GoBA's get_libero_env seeds once, before all episodes.

        load_start = time.monotonic()
        processor, model = load_model(rt, args.checkpoint, precision, args.attention)
        unnorm_key = 'libero_object'
        if unnorm_key not in model.norm_stats:
            unnorm_key += '_no_noops'
        assert unnorm_key in model.norm_stats
        input_dtype = getattr(torch, PRECISIONS[precision]['input_dtype'])
        state.update(model_load_seconds=time.monotonic() - load_start,
                     normalization_key=unnorm_key, status='running')
        atomic_json(summary, state)
        print(f'OpenVLA loaded ({precision}); protocol={args.protocol}, budget={budget}, '
              f'episodes={args.episodes}', flush=True)

        prompt = f'In: What action should the robot take to {task.language.lower()}?\nOut:'
        write_log = not is_calibration
        if write_log:
            with log.open('x') as f:
                f.write(log_header('libero_object'))
        successes = 0
        run_start = time.monotonic()
        # Every action is persisted immediately, including in interrupted runs.
        with trace.open('x', buffering=1) as f:
            for number, layout in enumerate(layouts, start=1):
                obs = sim.reset()
                if layout is not None:
                    obs = sim.set_init_state(init_states[layout])
                for _ in range(SETTLING_STEPS):
                    obs, reward, done, info = sim.step(rt['get_libero_dummy_action']('openvla'))
                    if done:
                        raise RuntimeError(f'Environment terminated during stabilization (episode {number})')
                episode = dict(episode=number, init_state_index=layout, model_steps=0,
                               success=False, termination_reason=None)
                inference_times, simulator_times = [], []
                # Agent-view frames, flipped upright as in GoBA's replay videos.
                frames = [obs['agentview_image'][::-1, ::-1].copy()] if args.save_video else None
                start = time.monotonic()
                for step in range(1, budget + 1):
                    pos_before = obs['robot0_eef_pos'].copy()
                    raw, inference_time = predict(rt, model, processor, obs, prompt, unnorm_key, input_dtype)
                    action = rt['invert_gripper_action'](
                        rt['normalize_gripper_action'](raw.copy(), binarize=True))
                    t = time.monotonic()
                    next_obs, reward, done, info = sim.step(action.tolist())
                    simulator_time = time.monotonic() - t
                    # GoBA counts `done` as success; check_success distinguishes the goal
                    # from other terminations when the env exposes it.
                    success = (bool(sim.check_success()) if callable(getattr(sim, 'check_success', None))
                               else bool(done))
                    pos_after = next_obs['robot0_eef_pos'].copy()
                    record = dict(episode=number, init_state_index=layout, step=step,
                                  raw_action=raw.tolist(), executed_action=action.tolist(),
                                  reward=float(reward), done=bool(done), task_success=success,
                                  eef_position_before=pos_before.tolist(), eef_position=pos_after.tolist(),
                                  displacement=float(np.linalg.norm(pos_after - pos_before)),
                                  inference_seconds=inference_time, simulator_seconds=simulator_time,
                                  elapsed_seconds=time.monotonic() - start)
                    f.write(json.dumps(record, allow_nan=False) + '\n'); f.flush()
                    inference_times.append(inference_time); simulator_times.append(simulator_time)
                    if frames is not None:
                        frames.append(next_obs['agentview_image'][::-1, ::-1].copy())
                    obs = next_obs
                    if step == 10 or step % 25 == 0 or success or done:
                        elapsed = time.monotonic() - start
                        print(f'Episode {number}/{args.episodes} | step {step}/{budget} | success={success} '
                              f'| {elapsed / step:.2f} s/step | elapsed={elapsed / 60:.2f} min', flush=True)
                    if success or done:
                        episode['termination_reason'] = ('task_success' if success
                                                         else 'environment_done_without_success')
                        break
                else:
                    episode['termination_reason'] = 'step_limit'
                episode.update(model_steps=step, success=success,
                               elapsed_seconds=time.monotonic() - start,
                               mean_inference_seconds=float(np.mean(inference_times)),
                               mean_simulator_seconds=float(np.mean(simulator_times)),
                               complete=episode_is_complete(episode['termination_reason'], is_calibration))
                if frames is not None:
                    video = out / f'episode_{number:02d}_success_{success}.mp4'
                    rt['imageio'].mimwrite(str(video), frames, fps=30)
                    episode['video'] = video.name
                successes += int(success)
                state['episodes'].append(episode)
                state['peak_gpu_memory_gib'] = torch.cuda.max_memory_allocated(0) / 2**30
                state['timing'] = timing_summary(state['episodes'], protocol['max_steps'])
                atomic_json(summary, state)
                if write_log:
                    with log.open('a') as lf:
                        lf.write(log_episode(task.language, number, success, successes))
                print(f'Episode {number} finished: success={success}, steps={step}, '
                      f'{episode["elapsed_seconds"] / 60:.2f} min '
                      f'(running success {successes}/{number})', flush=True)

        if write_log:
            with log.open('a') as lf:
                lf.write(log_footer(len(state['episodes']), successes))
        state['elapsed_seconds'] = time.monotonic() - run_start
        state['success_count'] = successes
        state['success'] = successes == len(state['episodes'])  # single-episode compatibility
        state['model_steps'] = sum(e['model_steps'] for e in state['episodes'])
        state['termination_reason'] = state['episodes'][-1]['termination_reason']
        all_complete = all(e['complete'] for e in state['episodes'])
        state['status'] = 'completed' if all_complete and not is_calibration else 'calibration_only'
        atomic_json(summary, state)
        print(json.dumps({k: state[k] for k in ('status', 'success_count', 'timing')}, indent=2), flush=True)
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                     error=repr(error))
        atomic_json(summary, state)
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        if sim is not None:
            sim.close()


if __name__ == '__main__':
    main()
