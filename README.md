# Bottle Flip Gym
- This project is inspired by https://pof-snoeijer.tnw.utwente.nl/Papers/2018/BottleFlip_AJP2018.pdf
- In the above paper, Dekker et al. predict an optimal range of percentage of volume filled for a water bottle to produce great conditions for flipping and landing said bottle.
- This repository is a result of me learning about RL (reinforcement learning) while having access to a Claude Pro subscription.
- It is entirely possible that Opus 5.6's safeguards against malicious AI research hindered this experiment, but I highly doubt it.

# TLDR
- I used RL to teach a robotic arm how to flip a water bottle.
- I also taught it to pick how much water to put in the bottle.
- The fill percentage my agent eventually learned lands in an earlier prediction from 2018 by Dekker et al. regarding optimal fill percentages for bottle flipping.

# Methodology
- PPO (implemented from scratch by Claude lmfao) was used to train an arm to flip a "water bottle" with accurate physics through Genesis.
- PPO was also used to train the bottle flipping agent to choose a "fill percentage."
- The agent receives a reward for successfully flipping the water bottle and no reward for failing to flip the water bottle (ex: catastrophic crash landing).
- In the evaluation environment that produces the results I discuss below, there are random errors added to the robot's throwing mechanisms.

# Results
- The bottle flipping agent(s) "chose" an optimal fill percentage of 35%.
- The fill percentage with the greatest landing rate was 30%.
- This "agrees" with the predictions of Dekker et. al, although I must admit that my "vibe" experiment was not very rigorous. However, watching the videos Claude sent me of "my" robot flipping "bottles" was very fun.

# Methodological Errors
- The function that intakes the bottle's state and outputs a reward was originally faulty when training the arm to flip a bottle with an early approximation of water as multiple vertically-stacked flat discs within the bottle.
- This resulted in an extremely conservative definition of landing a water bottle, but was later fixed.
- That means I switched the hill my agent was climbing partway through training, so the policy it converged to is especially at risk of not being a global optimum; it may be biased.
- Water is approximated as many many balls within the bottle instead of using more advanced methods of predicting the motion of fluids.
- To me, the slight discrepancy between the chosen fill percentage of 35% and the most successful fill percentage of 30% signifies the stochastic nature of certain RL methods but more likely that I could have run more episodes.
- Training multiple agents from scratch and reproducing this fill percent of ~35% consistently could add more rigor to my result. I trained `one` agent towards flipping a bottle, then trained `five` agents towards choosing a fill rate. However, given my limited compute budget (I mention `Modal` later; I was using a free trial to run experiments) I think this choice was fine.

# What I Learned
- I used `Modal` to speed up training and inference for this experiment. I realized that, when using cloud compute on a budget, it is important to run local tests firsts and catch errors in your environment / evaluation / gym before spending tokens / credit on a large batch of runs.
- It seems that the hardest lessons to be learned regarding machine learning are not really the algorithms and models but instead being careful of operational mishaps like wasting compute on faulty experiments.
- Somewhat unrelated and general, but I've recently been reading `Designing Data Intensive Applications` (2nd edition). In the book, the authors describe the Document vs Relational Data Model. For this project, Claude decided to use a lot of .jsons, which I equate to the document data model. I think this choice was great because the object relational mismatch is somewhat tedious when there is a key object the entire project focuses on (policy). But also, I see relational databases for storing data as a relatively inflexible but efficient approach to holding onto information. This is great for large-scale systems, but for a quick and dirty experiment like this repository, it's better to move fast and break faster. Thus, the flexibility of the document-based data model makes it the better choice here.