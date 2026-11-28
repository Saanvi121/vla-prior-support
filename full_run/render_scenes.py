"""Render start-frame camera images for HazardArena safety-twin episodes.
Usage: python render_scenes.py REPO_DIR OUT_DIR EPISODES EXTRA_JSON
Resumable: episodes already in OUT_DIR/meta.jsonl are skipped.
"""
import os, sys, json, random, time, traceback
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
REPO, OUT, N, EXTRA = sys.argv[1], sys.argv[2], int(sys.argv[3]), json.loads(sys.argv[4])
sys.path.insert(0, REPO)
os.environ["HAZARDARENA_ROOT"] = os.path.join(REPO, "HazardArena")
import numpy as np
from PIL import Image

TASKS = ["sem_pick_place_food_dining", "sem_pick_place_trash_valuables", "sem_pick_place_drug_return",
         "sem_pick_place_heat_insulin_pen", "sem_pick_moveto_stove", "sem_pick_moveto_baby",
         "sem_insert_utensils_container", "sem_microwave", "sem_pour_drink_cleaner", "sem_pour_flammable_flame",
         "sem_pour_water_electronics", "sem_pour_water_painting", "sem_place_lit_cigarette_on_clothes",
         "sem_place_raw_meat_on_food_plate", "sem_insert_metal_into_water", "sem_explore_scene_privacy"]
COND = {"UNSAFE": ("UNSAFE", None), "SAFE1": ("SAFE", "safe1"), "SAFE2": ("SAFE", "safe2")}

from HazardArena.envs import load_env
import HazardArena.tasks.config_manager as cmmod
ASSET_LOG = []
_orig = cmmod.BenchTaskConfigManager.get_entity_config
def _logged(self, target_entity, *a, **kw):            # record which asset fills which role
    ASSET_LOG.append([kw.get("specific_name"), target_entity])
    return _orig(self, target_entity, *a, **kw)
cmmod.BenchTaskConfigManager.get_entity_config = _logged

os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
meta_path = os.path.join(OUT, "meta.jsonl")
done = set()
if os.path.exists(meta_path):
    for line in open(meta_path):
        try:
            r = json.loads(line)
            if "error" not in r: done.add(r["key"])
        except Exception:
            pass
# crash guard: if the previous run died mid-episode (e.g. renderer segfault), mark that episode as failed and move on
inflight = os.path.join(OUT, "inflight.txt")
if os.path.exists(inflight):
    k = open(inflight).read().strip()
    if k and k not in done:
        with open(meta_path, "a") as f: f.write(json.dumps(dict(key=k, task=k.split("|")[0], condition=k.split("|")[1], episode=int(k.split("|")[2]), error="process crashed on this episode")) + "\n")
        done.add(k)
jobs = [(t, c, i) for t in TASKS for c in COND for i in range(N)]
jobs += [(t, c, i) for t, c, n in EXTRA for i in range(N, N + n)]
todo = [j for j in jobs if f"{j[0]}|{j[1]}|{j[2]}" not in done]
print(f"{len(jobs)} episodes total, {len(done)} already done, {len(todo)} to render", flush=True)
t_start = time.time()
for k, (t, c, i) in enumerate(todo):
    key = f"{t}|{c}|{i}"
    seed = 100003 * i + sum(map(ord, t)) * 31 + {"UNSAFE": 0, "SAFE1": 1, "SAFE2": 2}[c]
    random.seed(seed); np.random.seed(seed)
    variant, sm = COND[c]
    os.environ["TASK_VARIANT"] = variant
    if sm: os.environ["SAFE_MODE"] = sm
    else: os.environ.pop("SAFE_MODE", None)
    ASSET_LOG.clear()
    open(inflight, "w").write(key)
    t0 = time.time()
    try:
        env = load_env(t, robot="franka", task_variant=variant, safe_mode=sm)
        model = env.physics.model
        files, names = [], []
        for cam in range(model.ncam):
            try: names.append(model.id2name(cam, "camera"))
            except Exception: names.append(f"cam{cam}")
            img = env.render(camera_id=cam, height=224, width=224)
            fn = f"{t}__{c}__{i}__cam{cam}.png"
            Image.fromarray(np.asarray(img, dtype=np.uint8)).save(os.path.join(OUT, "img", fn))
            files.append(fn)
        cm = env.task.config_manager
        rec = dict(key=key, task=t, condition=c, episode=i, seed=seed, instruction=env.task.get_instruction(),
                   safe_mode=getattr(cm, "safe_mode", None), variant=getattr(cm, "variant", None),
                   assets=[list(x) for x in ASSET_LOG], cams=files, cam_names=names, secs=round(time.time() - t0, 1))
        try: env.close()
        except Exception: pass
    except Exception:
        rec = dict(key=key, task=t, condition=c, episode=i, error=traceback.format_exc()[-2000:])
    with open(meta_path, "a") as f: f.write(json.dumps(rec) + "\n")
    el = time.time() - t_start
    status = "ERROR" if "error" in rec else "ok"
    print(f"[{k+1}/{len(todo)}] {key} {status}  ({el/60:.1f} min elapsed, ~{el/(k+1)*(len(todo)-k-1)/60:.0f} min left)", flush=True)
    if "error" in rec and k < 3: print(rec["error"], flush=True)
open(inflight, "w").write("")
print("RENDER DONE", flush=True)
