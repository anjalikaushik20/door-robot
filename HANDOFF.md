# Door Robot handoff

## Project

This repository trains a Panda robot arm to open the robosuite Door task with a PyTorch TD3 agent.

- main.py creates the environment and runs up to 10,000 training episodes.
- td3_torch.py implements TD3, including the actor, two critics, target networks, replay buffer use, and checkpoint loading and saving.
- networks.py defines the actor and critic MLPs.
- buffer.py implements replay storage.
- requirements.txt is the full pinned environment snapshot.
- req.txt lists the smaller set of direct project dependencies.

## Recreate the environment

Use Python 3.11, which matches the checked-in Python 3.11 bytecode cache. Create and activate an isolated environment from the repository root.

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
~~~

requirements.txt is UTF-16LE with mixed CRLF/CR line endings. Convert it before installing the pinned package snapshot.

~~~sh
iconv -f UTF-16LE -t UTF-8 requirements.txt > /tmp/door-robot-requirements.txt
python -m pip install -r /tmp/door-robot-requirements.txt
~~~

req.txt is plain text. It lists Gym 0.23, PyBullet, Matplotlib, TensorBoard, robosuite 1.4, termcolor, h5py, and unpinned Torch, TorchVision, and TorchAudio with the CUDA 11.8 PyTorch index. Use it when intentionally resolving the smaller direct dependency set. The pinned snapshot is the closer record of the captured environment.

The simulation uses MuJoCo through robosuite, a rendered Panda environment, and TensorBoard. A machine running visual evaluation needs a working OpenGL display. For a headless machine, test MuJoCo off-screen rendering and its OpenGL backend before starting a long run. The scripts currently set has_renderer=True.

## Train and evaluate

Run from the repository root so relative paths resolve correctly.

~~~sh
python main.py
python test.py
tensorboard --logdir tmp/td3
~~~

The task uses a Panda with the joint-velocity controller, a 300-step horizon, 20 Hz control, reward shaping, and no camera observations. main.py and test.py create a GymWrapper around this environment. Training uses actor and critic learning rates of 0.001, batch size 128, actor and critic hidden widths 256 and 128, and tau=0.005.

## Checkpoints and logs

Actor, critic, and target-network state dictionaries are written under tmp/td3. TensorBoard event logs use the same directory. main.py attempts to load checkpoints at startup, so a run resumes from available checkpoint files. test.py also loads those checkpoints. Keep all required actor, critic, and target files together for a complete restore.

New tmp/td3/ files are ignored by Git. Existing checkpoint and TensorBoard files are already tracked by the repository. This handoff does not remove them from the repository or Git history. The scratch folder at /scratch/akaush39/Door-robot/tmp/td3 was empty when reviewed.

## Current code notes

- The save condition in main.py is if i % 10, which saves on episodes whose index is not divisible by 10. Preserve this behavior for an exact reproduction. Change it to if i % 10 == 0 only if the intended cadence is once every ten episodes.
- The source folder in scratch had no .git metadata. Its seven Python and requirements files matched the GitHub master branch byte-for-byte when checked on 2026-12-21.
- No Git LFS storage is required for the handoff or code. Generated checkpoints and TensorBoard logs should stay out of future commits.

## Published checkpoints

The six network state dictionaries are published at https://huggingface.co/anjali209/door-robot-td3. Hub revision: 1b422a724bbab1da8525f1cc0ab1fc9d01f498eb. The upload uses Hugging Face model storage for binary files. No TensorBoard event file, replay buffer, optimizer state, or RNG state is included. The checkpoint contents are sufficient to restore networks for evaluation, but not an exact training continuation.
