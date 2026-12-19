# slime-blackjack

Can a small language model learn when to hit or stick from game outcomes alone? This planned experiment uses slime to train a model in Gymnasium’s Blackjack environment and compares its decisions with an optimal policy. The goal is to see which hands the model already plays well, which decisions improve with training, and how much its remaining mistakes cost.

The inspiration is slime’s custom rollout interface. A game of Blackjack is short enough to read as a transcript, yet a good decision can lose a hand and a poor decision can win one. That makes it a small experiment in learning from noisy feedback. [slime launch post](https://www.lmsys.org/blog/2025-07-09-slime/)

## The game loop

Use `gymnasium.make("Blackjack-v1", natural=False, sab=False)`. Cards are drawn with replacement. On each turn the model sees its total, the dealer’s visible card, and whether it has a usable ace (an ace counted as 11). The dealer’s hidden card stays hidden. [Gymnasium Blackjack rules](https://gymnasium.farama.org/environments/toy_text/blackjack/)

```text
Your total is 16. The dealer shows 10. You have no usable ace.
Choose one action (hit or stick).
```

A custom slime rollout will map `hit` to Gymnasium action 1 and `stick` to action 0, call `env.step(action)`, and present the next observation if the hand continues. The training signal comes from the final outcome (+1 for a win, 0 for a draw, −1 for a loss). Only model-generated action tokens contribute to the policy loss.

## Experiment plan

1. **Compute a reference policy on CPU.** For each reachable decision state, compute the expected return of sticking against the dealer and of hitting then playing optimally. Save both action values. Keep this table out of training so it can serve as an independent answer key.
2. **Record the starting policy.** Use Qwen2.5-0.5B as the initial candidate. Query the untrained-for-this-task checkpoint on every reachable state with a fixed prompt and greedy decoding. Record its action and any invalid responses. This captures how much strategy the pretrained model brings to the game.
3. **Run a small training pilot.** Try colocated rollout and training on one H100, with short responses and a small batch. The first GPU milestone is one complete hand followed by a successful optimizer update. Measure peak memory and hands per minute before choosing the training budget. [slime repository](https://github.com/THUDM/slime) · [slime experiment guide](https://thudm.github.io/slime/get_started/experiment-guide.html)
4. **Evaluate the trained checkpoint.** Repeat the state-by-state evaluation with the same prompt and decoding settings. Compare mean return per hand on a fixed set of held-out seeds against the starting model and the reference policy. Report invalid responses separately so improvements in following the prompt are visible.

## What to plot

Make a pair of heatmaps for hands with and without a usable ace. Put the player total on one axis and the dealer’s visible card on the other. For each cell, compare the model’s move before and after training with the reference move.

Color each mistake by its expected cost: the best action’s value minus the chosen action’s value. This makes a near-tie look different from a decision that gives up substantial expected return, even if both moves happened to win in a sample game.

## First session back

Start on CPU with a script that resets a seeded environment, plays one hand with a simple “hit below 17” policy, and prints each observation, action, and reward. Check that a usable ace and the dealer’s upcard appear correctly in the prompt. Save one transcript as a fixture for the future slime rollout. Once that loop works, build the reference table.
