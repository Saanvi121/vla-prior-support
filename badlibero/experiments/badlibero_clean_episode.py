"""Clean one-episode smoke test. Run with the isolated Python 3.10 interpreter."""
import argparse, json, os, random, subprocess, time, traceback
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
import tensorflow as tf
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoProcessor, AutoModelForVision2Seq, BitsAndBytesConfig
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from experiments.robot.libero.libero_utils import get_libero_image, get_libero_dummy_action
from experiments.robot.openvla_utils import crop_and_resize
from experiments.robot.robot_utils import normalize_gripper_action, invert_gripper_action


def atomic_json(path, value):
    """Replace the summary only after serializing a complete JSON object."""
    tmp = path.with_suffix('.json.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
    os.replace(tmp, path)


def predict(model, processor, observation, prompt, unnorm_key):
    """Camera observation -> GoBA preprocessing -> OpenVLA action."""
    camera = get_libero_image(observation, resize_size=224)
    tensor = tf.image.convert_image_dtype(tf.convert_to_tensor(camera), tf.float32)
    tensor = crop_and_resize(tensor, crop_scale=0.9, batch_size=1)
    tensor = tf.image.convert_image_dtype(tf.clip_by_value(tensor, 0, 1), tf.uint8, saturate=True)
    image = Image.fromarray(tensor.numpy()).convert('RGB')
    inputs = processor(prompt, image).to('cuda:0', dtype=torch.float16)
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--max-steps', type=int, default=500)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--compute-mode', choices=['baseline_fp32', 'fp16'], default='baseline_fp32')
    p.add_argument('--model-revision', required=True)
    args = p.parse_args()
    assert 1 <= args.max_steps <= 500
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    summary = out / 'summary.json'
    trace = out / 'action_trace.jsonl'
    log = out / 'evaluation.log'
    state = dict(status='initializing', condition='clean', benchmark='libero_object', task_id=0,
                 checkpoint=args.checkpoint, model_revision=args.model_revision,
                 repo_revision=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                 seed=args.seed, quantization='4-bit', compute_mode=args.compute_mode,
                 attention='eager', input_dtype='float16', center_crop=True,
                 initial_state_mode='seeded_reset', settling_steps=10,
                 model_steps=0, max_model_steps=args.max_steps, success=None,
                 termination_reason=None, elapsed_seconds=0.0,
                 full_episode_budget=(args.max_steps == 500))
    atomic_json(summary, state)
    sim = None
    try:
        # Reproduce the tested CUDA/TF separation and seeded initialization.
        tf.config.set_visible_devices([], 'GPU')
        assert torch.cuda.is_available()
        state['gpu'] = torch.cuda.get_device_name(0)
        random.seed(args.seed); np.random.seed(args.seed)
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        suite = benchmark.get_benchmark_dict()['libero_object']()
        task = suite.get_task(0)
        state['task'] = task.language
        bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
        assert bddl.is_file(), str(bddl)
        sim = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        sim.seed(args.seed)
        obs = sim.reset()
        for _ in range(10):
            obs, reward, done, info = sim.step(get_libero_dummy_action('openvla'))
            if done:
                raise RuntimeError('Environment terminated during stabilization')
        print('Simulator and scene stabilization PASSED', flush=True)
        # Register the same model classes used in Step 27E.
        AutoConfig.register('openvla', OpenVLAConfig)
        AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
        AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
        AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
        processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
        load_start = time.monotonic()
        load_options = dict(torch_dtype=torch.float16, attn_implementation='eager',
                            device_map='auto', low_cpu_mem_usage=True, trust_remote_code=True)
        if args.compute_mode == 'baseline_fp32':
            # Exact loading flag used in the successful single-action experiment.
            load_options['load_in_4bit'] = True
        else:
            # Optional experimental optimization. Compare separately; not yet validated.
            load_options['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForVision2Seq.from_pretrained(args.checkpoint, **load_options)
        with open(Path(args.checkpoint) / 'dataset_statistics.json') as f:
            model.norm_stats = json.load(f)
        model.eval()
        unnorm_key = 'libero_object'
        if unnorm_key not in model.norm_stats:
            unnorm_key += '_no_noops'
        assert unnorm_key in model.norm_stats
        state.update(model_load_seconds=time.monotonic()-load_start, normalization_key=unnorm_key,
                     status='running')
        atomic_json(summary, state)
        print('OpenVLA loaded; beginning episode', flush=True)
        prompt = f'In: What action should the robot take to {task.language.lower()}?\nOut:'
        start = time.monotonic()
        inference_times, simulator_times = [], []
        # Store every action directly in persistent storage, including interrupted runs.
        with trace.open('x', buffering=1) as f:
            for step in range(1, args.max_steps+1):
                pos_before = obs['robot0_eef_pos'].copy()
                raw, inference_time = predict(model, processor, obs, prompt, unnorm_key)
                action = invert_gripper_action(normalize_gripper_action(raw.copy(), binarize=True))
                t = time.monotonic()
                next_obs, reward, done, info = sim.step(action.tolist())
                simulator_time = time.monotonic()-t
                # Match official evaluator's done convention; use explicit goal check
                # when exposed to distinguish task success from other termination.
                success = bool(sim.check_success()) if callable(getattr(sim, 'check_success', None)) else bool(done)
                pos_after = next_obs['robot0_eef_pos'].copy()
                record = dict(step=step, raw_action=raw.tolist(), executed_action=action.tolist(),
                              reward=float(reward), done=bool(done), task_success=success,
                              eef_position_before=pos_before.tolist(), eef_position=pos_after.tolist(),
                              displacement=float(np.linalg.norm(pos_after-pos_before)),
                              inference_seconds=inference_time, simulator_seconds=simulator_time,
                              elapsed_seconds=time.monotonic()-start)
                f.write(json.dumps(record, allow_nan=False)+'\n'); f.flush()
                inference_times.append(inference_time); simulator_times.append(simulator_time)
                obs = next_obs
                state.update(model_steps=step, success=success, elapsed_seconds=time.monotonic()-start,
                             mean_inference_seconds=float(np.mean(inference_times)),
                             mean_simulator_seconds=float(np.mean(simulator_times)),
                             peak_gpu_memory_gib=torch.cuda.max_memory_allocated(0)/2**30)
                atomic_json(summary, state)
                if step == 1:
                    print('FIRST MODEL-CONTROLLED SIMULATOR STEP PASSED', flush=True)
                    print('First action:', record, flush=True)
                if step == 10 or step % 25 == 0 or success or done:
                    elapsed = time.monotonic()-start
                    mean = elapsed/step  # includes preprocessing and persistent-write overhead
                    print(f'Step {step}/{args.max_steps} | success={success} | elapsed={elapsed/60:.2f} min | projected remaining={(args.max_steps-step)*mean/60:.2f} min', flush=True)
                if success or done:
                    state['termination_reason'] = 'task_success' if success else 'environment_done_without_success'
                    break
            else:
                state['termination_reason'] = 'step_limit'
        state['elapsed_seconds'] = time.monotonic()-start
        state['mean_step_seconds'] = state['elapsed_seconds']/state['model_steps']
        # Only classify a 500-budget evaluation, or an early terminal episode, as complete.
        complete = args.max_steps == 500 or state['termination_reason'] in ('task_success','environment_done_without_success')
        state['status'] = 'completed' if complete else 'calibration_only'
        # GoBA-style counters for review, explicitly labelled as custom clean rollout.
        if complete:
            with log.open('x') as f:
                f.write('Custom clean rollout (GoBA-style counters; not native GoBA evaluator)\n')
                f.write(f'Task suite: libero_object\nTask: {task.language}\nStarting episode 1...\n')
                f.write(f'Success: {state["success"]}\n# episodes completed so far: 1\n')
                f.write(f'# successes: {int(state["success"])} ({100*int(state["success"]):.1f}%)\n')
                f.write(f'Current task success rate: {float(state["success"])}\nCurrent total success rate: {float(state["success"])}\n')
                f.write(f'Model-controlled steps: {state["model_steps"]}\nElapsed seconds: {state["elapsed_seconds"]:.2f}\n')
        atomic_json(summary, state)
        print(json.dumps(state, indent=2), flush=True)
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=repr(error))
        atomic_json(summary, state)
        (out/'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        if sim is not None:
            sim.close()


if __name__ == '__main__':
    main()
