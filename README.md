# Door Robot

A TD3 (Twin Delayed DDPG) agent, written from scratch in PyTorch, that trains a simulated Franka Panda arm to open a door in the [robosuite](https://robosuite.ai/) `Door` environment.

## How it works

The arm is under joint-velocity control at 20 Hz, with shaped rewards and a 300-step limit per episode. The agent reads a 46-dimensional state vector (no camera images) and outputs 8 actions.

| File | Contents |
|---|---|
| `main.py` | Training loop, up to 10,000 episodes |
| `test.py` | Runs a trained policy for 3 episodes with rendering |
| `td3_torch.py` | TD3 agent: twin critics, delayed actor updates, soft target updates, target action noise |
| `networks.py` | Actor and critic networks (two hidden layers, 256 and 128 units) |
| `buffer.py` | Replay buffer |
| `tmp/td3/` | Trained weights for the six networks, and a TensorBoard log |

## Results

The TensorBoard log covers one run of 2,743 episodes on 3 May 2026. The score is the total shaped reward per episode.

| Episodes | Mean score |
|---|---|
| First 100 | 0.3 |
| Last 100 | 22.9 |
| Best single episode (1,467) | 241.0 |

Learning was slow and uneven: the average stayed below 6 in every block of 250 episodes until the last 243, where it was 20.5. A door-opening success rate was not measured.

## Setup

Python 3.11, from the repository root:

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the full environment. `requirements-direct.txt` lists only the direct dependencies.

## Usage

Run both scripts from the repository root, because the checkpoint path `tmp/td3/` is relative. Both open a render window, so they need a display.

```bash
python main.py                  # train
python test.py                  # watch the trained policy
tensorboard --logdir tmp/td3    # view scores
```

`main.py` loads the weights in `tmp/td3/` at startup, continues from them, and overwrites them as it trains. To start from scratch, move those files elsewhere first. The weights are also on [Hugging Face](https://huggingface.co/anjali209/door-robot-td3).

See [HANDOFF.md](HANDOFF.md) for environment and checkpoint notes.
