# Bottle Flip Gym
- This project is inspired by https://pof-snoeijer.tnw.utwente.nl/Papers/2018/BottleFlip_AJP2018.pdf
- In the above paper, Dekker et al. predict an optimal range of percentage of volume filled for a water bottle to produce great conditions for flipping and landing said bottle.
- This repository is a result of me learning about RL (reinforcement learning) while having access to a Claude Pro subscription.
- It is entirely possible that Opus 5.6's safeguards against malicious AI research hindered this experiment, but I highly doubt it.

# Methodology
- PPO (implemented from scratch by Claude lmfao) was used to train an arm to flip a "water bottle" with accurate physics through Genesis.
- PPO was also used to train the bottle flipping agent to choose a "fill percentage."
- The agent receives a reward for successfully flipping the water bottle and no reward for failing to flip the water bottle (ex: catastrophic crash landing).
- In the evaluation environment that produces the results I discuss below, there are random errors added to the robot's throwing mechanisms.

# Results
- The bottle flipping agent(s) "chose" an optimal fill percentage of 35%.
- The fill percentage with the greatest landing rate was 30%.
- This "agrees" with the predictions of Dekker et. al, although I must admit that my "vibe" experiment was not very rigorous. However, watching the videos Claude sent me of "my" robot flipping "bottles" was very fun.