# Door Robot

A TD3 (Twin Delayed DDPG) agent, written from scratch in PyTorch, that trains a Franka Panda arm to open a door in the [robosuite](https://robosuite.ai/) `Door` environment.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Train, with scores logged to TensorBoard and checkpoints saved to `tmp/td3/`:

```bash
python main.py
tensorboard --logdir tmp/td3
```

Watch a trained policy for 3 episodes, without exploration noise:

```bash
python test.py
```

`main.py` loads the checkpoints in `tmp/td3/` at startup, so training continues from them. The trained actor and critic weights are also on [Hugging Face](https://huggingface.co/anjali209/door-robot-td3).

## How it works

The arm is under joint-velocity control at 20 Hz, with shaped rewards and a 300-step limit per episode. Training runs for up to 10,000 episodes.

| File | Contents |
|---|---|
| `td3_torch.py` | TD3 agent: twin critics, delayed and soft target updates, action smoothing |
| `networks.py` | Actor and critic networks |
| `buffer.py` | Replay buffer |
| `main.py` | Training loop |
| `test.py` | Evaluation with rendering |

See [HANDOFF.md](HANDOFF.md) for environment notes.
