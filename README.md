# Snake Game AI — Deep Q-Learning

An AI agent that learns to play Snake from scratch using Deep Q-Learning (DQN), trained on a custom 20x20 grid-based Snake environment built with Pygame.

## Problem

Train an agent that can, on its own:
- Learn how to move properly
- Avoid walls and its own body
- Find and eat food efficiently
- Maximize its score

## Approach

**Game environment** (`game.py`) — a 20x20 grid Snake game with collision detection (walls + self), random food placement, and score tracking, built with Pygame.

**State representation** — an 11-value vector per step:
- 3 values for danger (straight, right, left of current heading)
- 4 values for current direction (one-hot: left/right/up/down)
- 4 values for food direction relative to the snake's head

**Actions** — one of 3 relative moves (straight, right turn, left turn), one-hot encoded. The agent can never reverse directly into itself.

**Model** (`model.py`) — a small fully connected network (`Linear_QNET`):
- Input: 11 neurons
- Hidden layer: 256 neurons (ReLU)
- Output: 3 neurons (one per possible move)

**Training** (`agent.py`) — a `QTrainer` using:
- Mean squared error loss, Adam optimizer, gradient descent
- Experience replay: up to 100,000 transitions stored, sampled in batches of 1000
- Epsilon-greedy exploration, decaying as games played increases
- Short-term (per-step) and long-term (per-episode, replayed batch) training

**Key parameters:** learning rate 0.001, discount γ = 0.9, batch size 1000, memory size 100,000.

## Results

- Early training: mostly random, poor decisions
- After roughly 15 minutes of training: noticeably better decisions and longer survival
- The agent consistently learned to find food and avoid self-collisions

## Challenges

- **Model save/load** — had to build the model structure before loading saved weights.
- **Training stability** — the agent would sometimes regress; fixed by tuning epsilon decay and learning rate.
- **Sparse rewards** — reward signal was rare (only on eating food or dying); fixed by adding small shaping rewards for moving closer to / farther from the food.
- **Invalid moves** — blocked direct-reversal moves that would cause instant self-collision.

## What's next

- Try convolutional layers for richer state input
- Prioritized experience replay and double Q-learning to reduce overestimation
- Adaptive learning rate and improved reward shaping
- Training/score visualization and logging
- Resume training from a previously saved model instead of starting fresh

## Running it

Requires `pygame`, `numpy`, and `tensorflow`.

```bash
pip install pygame numpy tensorflow
python agent.py
```

This launches the game window and starts training; progress (game number, score, running record) prints to the console.

## Code structure

| File | Purpose |
|---|---|
| `game.py` | Pygame-based Snake environment: movement, collision detection, food placement, rendering |
| `model.py` | `Linear_QNET` (the Q-network) and `QTrainer` (training step / loss / optimizer) |
| `agent.py` | `Agent` class (state extraction, memory, epsilon-greedy action selection) and the training loop |

## Report

Full project report — problem statement, architecture, results, and challenges — is in [`Snake Game AI – Project Report.pdf`](Snake%20Game%20AI%20%E2%80%93%20Project%20Report.pdf).
