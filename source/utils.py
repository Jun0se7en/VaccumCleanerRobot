import numpy as np
import random

# Define epsilon-greedy method
def epsilon_greedy(env, Q_table, state, epsilon = 0.9):
    if random.random() < epsilon:
        return random.randint(0, len(env.ACTIONS) - 1) # Explore
    else:
        return np.argmax(Q_table[(state.x, state.y)]) # Exploit
    