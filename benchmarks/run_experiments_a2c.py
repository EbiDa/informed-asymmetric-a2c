import os
import subprocess
import multiprocessing
#
# Copyright (C) 2026 Daniel Ebi
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
#


import tqdm

def run_experiment(env, algo, seed, args, silent, debug, warnings):
    cmd = ["python"]
    if warnings:
        cmd.append(warnings)
    if debug:
        cmd.extend(["-m", "ipdb", "-c", "continue"])

    args.extend(["--seed", str(seed)])
    cmd.extend(["./asym-rlpo/main_a2c.py", env, algo] + args)
    
    print(" ".join(cmd))
    with open(os.devnull, "w") as fnull:
        result = subprocess.run(cmd, stdout=None if not silent else fnull, stderr=None if not silent else fnull)
    
    if result.returncode == 0:
        print("SUCCESS")
    else:
        print("FAILED")

def run_experiment_wrapper(args):
    return run_experiment(*args)

def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def main():
    os.environ["WANDB_MODE"] = "online" # for offline runs: "dryrun"
    os.environ["WANDB_CONSOLE"] = "off"
    os.environ["WANDB_SILENT"] = "true"

    envs = [
        # "POMDP-heavenhell_3-episodic-v0",
        # "POMDP-shopping_5-episodic-v1",
        # "PO-pos-CartPole-v1",
        # "../gym-gridverse/yaml/gv_memory_four_rooms.7x7.yaml",
        # "../gym-gridverse/yaml/gv_memory_four_rooms.9x9.yaml",
        # "../gym-gridverse/yaml/gv_memory_four_rooms.7x7.yaml --latent-type GV-MEMORY",
        # "../gym-gridverse/yaml/gv_memory_four_rooms.9x9.yaml --latent-type GV-MEMORY",
        # "extra-cleaner-v0",
        "extra-car-flag-v0",
    ]

    algos = ["a2c", "asym-a2c", "asym-a2c-state", "informed-asym-a2c"]

    args = [
        "--max-simulation-timesteps", "4250000",
        "--max-episode-timesteps", "100",
        "--simulation-num-episodes", "2",
        "--negentropy-value-from", "0.03",
        "--negentropy-value-to", "0.003",
        "--optim-lr-actor", "0.001",
        "--optim-lr-critic", "0.001",
        "--gv-state-grid-model-type", "cnn",
        "--gv-observation-grid-model-type", "fc",
        "--gv-information-grid-model-type", "fc"
    ]

    warnings = "-W ignore"  # Set empty string if warnings should be enabled
    silent = True
    debug = False
    
    # Check for verbose or debug mode
    import sys
    #if "-v" in sys.argv:
    #     silent = True
    #     sys.argv.remove("-v")
    print("running with standard output")
    #else:
    #    print("running without standard output")
    
    #if "--debug" in sys.argv:
    # debug = True
    # silent = False
    #     sys.argv.remove("--debug")
    # print("running with debugging")
    
    # Create a pool of workers to run experiments in parallel
    seeds = list(range(20))
    tasks = [(env, algo, seed, args, silent, debug, warnings) for env in envs for algo in algos for seed in seeds]
    
 
    chunk_size = 40
    with tqdm.tqdm(total=len(tasks)) as pbar:
        for batch in chunks(tasks, chunk_size):
            with multiprocessing.Pool(processes=multiprocessing.cpu_count()) as pool:
                for _ in pool.imap_unordered(run_experiment_wrapper, batch):
                    pbar.update(1)


if __name__ == "__main__":
    main()
