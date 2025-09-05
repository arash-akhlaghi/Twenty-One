# Import required libraries
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import random
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('default')
sns.set_palette("husl")

class TwentyOneEnv(gym.Wrapper):
    """
    Wrapper for the Blackjack environment to rename it as Twenty-One
    and provide consistent interface
    """
    def __init__(self, render_mode='rgb_array'):
        env = gym.make('Blackjack-v1', render_mode=render_mode)
        super().__init__(env)
        self.env_name = "TwentyOne-v1"
    
    def __str__(self):
        return f"<{self.env_name}>"
    
    def __repr__(self):
        return f"TwentyOneEnv({self.env_name})"

# Create the Twenty-One environment
def make_twenty_one_env(render_mode='rgb_array'):
    """Factory function to create Twenty-One environment"""
    return TwentyOneEnv(render_mode=render_mode)

print("✅ Libraries imported successfully!")
print("✅ Twenty-One environment wrapper created!")
print("\nEnvironment Details:")
print("- Game: Twenty-One (card game)")
print("- Actions: 0=Stick, 1=Hit")
print("- State: (player_sum, dealer_card, usable_ace)")
print("- Rewards: +1 (win), 0 (draw), -1 (loss)")

env = make_twenty_one_env(render_mode='rgb_array')
np.random.seed(42)
random.seed(42)
env.action_space.seed(42) 

print(f"Environment created: {env}")
print(f"Random seeds set to 42 for reproducibility")

print(f"Action space: {env.action_space}")
print(f"Observation space: {env.observation_space}")
print("Actions : 1 = Stick, 0 = Hit") 
state , info = env.reset(seed=42)
print(f"Initial state: {state}")
print("State format: (player_sum, dealer_card, usable_ace)")
print(f"Player sum: {state[0]}, Dealer card: {state[1]}, Usable ace: {state[2]}")

def play_single_episode(env, policy_fn):
    episode_data = []
    state, _ = env.reset()
    done = False
    total_reward = 0
    print(f"String state : {state}")
    while not done:
        action = policy_fn(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        action_name =  "Hit" if action == 1 else "Stick"
        print(f"State: {state}, Action: {action_name}, Next State: {next_state}, Reward: {reward}")
        
        episode_data.append((state, action, reward, next_state))
        state = next_state
        total_reward += reward
        print(f"Episode finished with total reward: {total_reward}")
    return episode_data, total_reward

print("✅ Episode visualization function created!")
def random_policy(state):
    """Random policy that selects actions uniformly at random."""
    return np.random.choice([0, 1])

def conservative_policy(state):
    """Conservative policy that sticks if player sum is high, otherwise hits."""
    player_sum , dealer_card , usable_ace = state
    return 1 if player_sum < 17 else 0
print("--- Random Policy Episode ---")
episode_data, reward = play_single_episode(env, random_policy)

print("\n--- Conservative Policy Episode ---")
episode_data, reward = play_single_episode(env, conservative_policy)

def analyze_state_distribution(env, policy_fn, episodes=1000):
    states_visited = []
    rewards_received = []

    for _ in range(episodes):
        state , _  = env.reset()
        action = policy_fn(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        states_visited.append(state)
        episode_reward += reward

    rewards_received.append(episode_reward)

    return states_visited, rewards_received

print("Analyzing random policy performance over 1000 episodes...")
states, rewards = analyze_state_distribution(env, random_policy, 1000)
print(f"Random policy - Average reward: {np.mean(rewards):.3f}, Win rate: {np.mean(np.array(rewards) > 0):.3f}")
print(f"Total states visited: {len(states)}")

def plot_state_analysis(states_visited, rewards, title="State Analysis"):
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Extract state components
    player_sums = [s[0] for s in states_visited]
    dealer_cards = [s[1] for s in states_visited]
    usable_aces = [s[2] for s in states_visited]
    
    # Player sum distribution
    ax1.hist(player_sums, bins=range(4, 23), alpha=0.7, color='skyblue', edgecolor='black')
    ax1.set_title('Player Sum Distribution')
    ax1.set_xlabel('Player Sum')
    ax1.set_ylabel('Frequency')
    ax1.grid(True, alpha=0.3)
    
    # Dealer card distribution
    ax2.hist(dealer_cards, bins=range(1, 12), alpha=0.7, color='lightcoral', edgecolor='black')
    ax2.set_title('Dealer Card Distribution')
    ax2.set_xlabel('Dealer Card')
    ax2.set_ylabel('Frequency')
    ax2.set_xticks(range(1, 11))
    ax2.grid(True, alpha=0.3)
    
    # Usable ace distribution
    ace_counts = [sum(usable_aces), len(usable_aces) - sum(usable_aces)]
    colors = ['lightgreen', 'orange']
    ax3.pie(ace_counts, labels=['Usable Ace', 'No Usable Ace'], autopct='%1.1f%%', colors=colors)
    ax3.set_title('Usable Ace Distribution')
    
    # Reward distribution
    ax4.hist(rewards, bins=[-1.5, -0.5, 0.5, 1.5], alpha=0.7, color='mediumpurple', edgecolor='black')
    ax4.set_title('Reward Distribution')
    ax4.set_xlabel('Reward')
    ax4.set_ylabel('Frequency')
    ax4.set_xticks([-1, 0, 1])
    ax4.set_xticklabels(['Loss (-1)', 'Draw (0)', 'Win (+1)'])
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()

plot_state_analysis(states, rewards, "Random Policy State Analysis")

def create_state_mapping():
    state_to_index = {}
    index_to_state = {}
    index = 0
    
    for player_sum in range(4, 22):  # 4-21
        for dealer_card in range(1, 11):  # 1-10 (A-10)
            for usable_ace in [False, True]:
                state_to_index[(player_sum, dealer_card, usable_ace)] = index
                index_to_state[index] = (player_sum, dealer_card, usable_ace)
                index += 1
    
    return state_to_index, index_to_state

# Test the mapping
state_to_index, index_to_state = create_state_mapping()
print(f"Total number of states: {len(state_to_index)}")
print(f"Sample mapping: {(12, 5, True)} -> {state_to_index[(12, 5, True)]}")
print(f"Reverse mapping: {state_to_index[(12, 5, True)]} -> {index_to_state[state_to_index[(12, 5, True)]]}")
print("✅ State mapping functions created and tested!")

def q_learning_agent(env, episodes=50000, alpha=0.1, gamma=0.95, epsilon=0.1, epsilon_decay=0.9995, min_epsilon=0.01):
    state_to_index , index_to_state = create_state_mapping()
    q_table = np.zeros((len(state_to_index),env.action_space.n))
    
    reward = []
    wins = 0
    q_deltas = []
    epsilons = []
    
    print(f"Q-learning initialized with {len(state_to_index)} states and {env.action_space.n} actions")
    print(f"Training parameters: episodes={episodes}, alpha={alpha}, gamma={gamma}, epsilon={epsilon}")
    for episode in range(episodes):
        state , _ = env.reset()
        done = False
        total_reward = 0
        old_q_table = q_table.copy()
        
        while not done :
            state_idx = state_to_index[state]
            if random.random() < epsilon:
                action = env.action_space.sample()
            else :
                action == np.argmax(q_table[state_idx])
                
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            
            if not done : 
                next_state_idx = state_to_index[next_state]
                best_next_q = np.max(q_table[next_state_idx])
            else : 
                best_next_q = 0 
            q_table[state_idx , action] += alpha*(reward + gamma * best_next_q - q_table[state_idx , action])
            state = next_state
        rewards.append(total_reward)
        if total_reward > 0 : 
            wins += 1
        q_deltas = np.mean(np.abs(q_table - old_q_table))
        q_deltas.append(q_deltas)
        epsilon.append(epsilon)
        epsilon = max(min_epsilon , epsilon * epsilon_decay)
        
        if (episode + 1 ) % 10000 == 0 : 
            win_rate = wins / 10000
            avg_reward = np.mean(rewards[-10000:])
            print(f"Episode {episode+1}: Win Rate = {win_rate:.3f}, Avg Reward = {avg_reward:.3f}, Epsilon = {epsilon:.3f}")
            wins = 0
            
    return q_table , state_to_index , rewards, q_deltas , epsilons

def sarsa_agent(env, episodes=50000, alpha=0.1, gamma=0.95, epsilon=0.1, epsilon_decay=0.9995, min_epsilon=0.01):
    """SARSA agent for Twenty-One"""
    state_to_index, index_to_state = create_state_mapping()
    q_table = np.zeros((len(state_to_index), env.action_space.n))
    
    rewards = []
    wins = 0
    q_deltas = []
    epsilons = []
    
    print(f"SARSA initialized with {len(state_to_index)} states and {env.action_space.n} actions")
    print(f"Training parameters: episodes={episodes}, alpha={alpha}, gamma={gamma}, epsilon={epsilon}")
    
    for episode in range(episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0
        old_q_table = q_table.copy()
        
        state_idx = state_to_index[state]
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state_idx])
        
        if not done:
                # Choose next action using epsilon-greedy (key SARSA characteristic)
                next_state_idx = state_to_index[next_state]
                if random.random() < epsilon:
                    next_action = env.action_space.sample()
                else:
                    next_action = np.argmax(q_table[next_state_idx])
                
                # SARSA update using actual next action (on-policy)
                q_table[state_idx, action] += alpha * (reward + gamma * q_table[next_state_idx, next_action] - q_table[state_idx, action])
                
                # Move to next state-action pair
                state = next_state
                state_idx = next_state_idx
                action = next_action
        else:
            # Terminal state update
            q_table[state_idx, action] += alpha * (reward - q_table[state_idx, action])
        
    rewards.append(total_reward)
    if total_reward > 0:
        wins += 1
    q_delta = np.mean(np.abs(q_table - old_q_table))
    q_deltas.append(q_delta)
    epsilons.append(epsilon)
    epsilon = max(min_epsilon, epsilon * epsilon_decay)
    
    # Progress reporting
    if (episode + 1) % 10000 == 0:
        win_rate = wins / 10000
        avg_reward = np.mean(rewards[-10000:])
        print(f"Episode {episode+1}: Win Rate = {win_rate:.3f}, Avg Reward = {avg_reward:.3f}, Epsilon = {epsilon:.3f}")
        wins = 0


    return q_table, state_to_index, rewards, q_deltas, epsilons

     

def evaluate_policy(env, q_table, state_to_index, episodes=10000):
    """Evaluate learned policy without exploration"""
    wins = 0
    total_rewards = 0
    
    for _ in range(episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            state_idx = state_to_index[state]
            action = np.argmax(q_table[state_idx])  # Always take best action
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        
        if episode_reward > 0:
            wins += 1
        total_rewards += episode_reward
    
    win_rate = wins / episodes
    avg_reward = total_rewards / episodes
    
    print(f"Policy Evaluation Results ({episodes} episodes):")
    print(f"Win Rate: {win_rate:.3f} ({win_rate*100:.1f}%)")
    print(f"Average Reward: {avg_reward:.3f}")
    
    return win_rate, avg_reward

def plot_policy_heatmap(q_table, state_to_index, title="Policy Heatmap"):
    """Create policy heatmap visualization"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Create separate policy matrices for usable ace scenarios
    policy_usable = np.zeros((18, 10))  # player_sum 4-21, dealer 1-10
    policy_no_usable = np.zeros((18, 10))
    
    for (player_sum, dealer_card, usable_ace), state_idx in state_to_index.items():
        best_action = np.argmax(q_table[state_idx])
        row = player_sum - 4  # Convert to 0-17 range
        col = dealer_card - 1  # Convert to 0-9 range
        
        if usable_ace:
            policy_usable[row, col] = best_action
        else:
            policy_no_usable[row, col] = best_action
    
    # Create heatmaps with proper labels
    sns.heatmap(policy_usable, annot=True, cmap='RdYlBu_r', ax=ax1, fmt='g',
               xticklabels=['A', '2', '3', '4', '5', '6', '7', '8', '9', '10'],
               yticklabels=range(4, 22), cbar_kws={'label': 'Action (0=Stick, 1=Hit)'})
    ax1.set_title(f'{title} - Usable Ace', fontsize=14)
    ax1.set_xlabel('Dealer Card', fontsize=12)
    ax1.set_ylabel('Player Sum', fontsize=12)
    
    sns.heatmap(policy_no_usable, annot=True, cmap='RdYlBu_r', ax=ax2, fmt='g',
               xticklabels=['A', '2', '3', '4', '5', '6', '7', '8', '9', '10'],
               yticklabels=range(4, 22), cbar_kws={'label': 'Action (0=Stick, 1=Hit)'})
    ax2.set_title(f'{title} - No Usable Ace', fontsize=14)
    ax2.set_xlabel('Dealer Card', fontsize=12)
    ax2.set_ylabel('Player Sum', fontsize=12)
    
    plt.tight_layout()
    plt.show()
    
    def plot_training_metrics(rewards, q_deltas, epsilons, title="Training Metrics"):
    """Create comprehensive training metrics dashboard"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Moving average of rewards
    window = 1000
    moving_avg = [np.mean(rewards[max(0, i-window):i+1]) for i in range(len(rewards))]
    ax1.plot(moving_avg, color='blue', linewidth=2)
    ax1.set_title('Average Reward (Moving Window)', fontsize=12)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Average Reward')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    
    # Q-value changes (log scale for better visualization)
    ax2.plot(q_deltas, color='green', linewidth=1, alpha=0.7)
    ax2.set_title('Q-Value Changes (Convergence)', fontsize=12)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Mean Absolute Q-Change')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)
    
    # Epsilon decay
    ax3.plot(epsilons, color='orange', linewidth=2)
    ax3.set_title('Epsilon Decay (Exploration)', fontsize=12)
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Epsilon')
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, max(epsilons) * 1.1)
    
    # Win rate over time
    window = 1000
    win_rates = []
    for i in range(0, len(rewards), window):
        batch = rewards[i:i+window]
        if len(batch) > 0:
            win_rate = sum(1 for r in batch if r > 0) / len(batch)
            win_rates.extend([win_rate] * len(batch))
    
    # Ensure win_rates matches rewards length
    win_rates = win_rates[:len(rewards)]
    
    ax4.plot(win_rates, color='purple', linewidth=2)
    ax4.set_title('Win Rate (Moving Window)', fontsize=12)
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Win Rate')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0, 1)
    ax4.axhline(y=0.4, color='red', linestyle='--', alpha=0.5, label='Good Performance')
    ax4.legend()
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()

# Create fresh environment for training
env = make_twenty_one_env(render_mode='rgb_array')
np.random.seed(42)
random.seed(42)
env.action_space.seed(42)

print("Starting agent training...")
print("This may take several minutes for 50,000 episodes each.")
print("=" * 60)

print("\nTraining Q-Learning Agent...")
q_table_ql, state_mapping, rewards_ql, q_deltas_ql, epsilons_ql = q_learning_agent(env)

print("\nTraining SARSA Agent...")
q_table_sarsa, _, rewards_sarsa, q_deltas_sarsa, epsilons_sarsa = sarsa_agent(env)

print("\nBoth agents training completed!")
print(f"Q-learning episodes: {len(rewards_ql)}")
print(f"SARSA episodes: {len(rewards_sarsa)}")

print("Evaluating Learned Policies...")
print("=" * 50)

print("\nQ-Learning Policy Evaluation:")
ql_win_rate, ql_avg_reward = evaluate_policy(env, q_table_ql, state_mapping)

print("\nSARSA Policy Evaluation:")
sarsa_win_rate, sarsa_avg_reward = evaluate_policy(env, q_table_sarsa, state_mapping)

print("\n Performance Comparison:")
print("=" * 30)
print(f"Algorithm    | Win Rate | Avg Reward")
print(f"-------------|----------|----------")
print(f"Q-Learning   | {ql_win_rate:.3f}    | {ql_avg_reward:.3f}")
print(f"SARSA        | {sarsa_win_rate:.3f}    | {sarsa_avg_reward:.3f}")
print(f"Difference   | {abs(ql_win_rate - sarsa_win_rate):.3f}    | {abs(ql_avg_reward - sarsa_avg_reward):.3f}")

# Determine better performing algorithm
if ql_win_rate > sarsa_win_rate:
    print(f"\n Q-Learning achieved higher win rate by {(ql_win_rate - sarsa_win_rate)*100:.1f}%")
elif sarsa_win_rate > ql_win_rate:
    print(f"\nSARSA achieved higher win rate by {(sarsa_win_rate - ql_win_rate)*100:.1f}%")
else:
    print(f"\n Both algorithms achieved identical win rates!")

print(f"\nPerformance Analysis:")
if ql_win_rate >= 0.4 and sarsa_win_rate >= 0.4:
    print("Both agents achieved good performance (>40% win rate)")
elif ql_win_rate >= 0.4 or sarsa_win_rate >= 0.4:
    print("One agent achieved good performance, the other may need more training")
else:
    print("Both agents may need more training or hyperparameter tuning")
    
    print("Generating Policy Visualizations...")
print("=" * 40)

# Visualize learned policies
print("\nQ-Learning Policy Heatmap:")
plot_policy_heatmap(q_table_ql, state_mapping, "Q-Learning Policy")

print("\nSARSA Policy Heatmap:")
plot_policy_heatmap(q_table_sarsa, state_mapping, "SARSA Policy")



print("Generating Training Metrics Visualizations...")
print("=" * 45)

# Visualize training progression
print("\nQ-Learning Training Metrics:")
plot_training_metrics(rewards_ql, q_deltas_ql, epsilons_ql, "Q-Learning Training Metrics")

print("\nSARSA Training Metrics:")
plot_training_metrics(rewards_sarsa, q_deltas_sarsa, epsilons_sarsa, "SARSA Training Metrics")

# Final comparative analysis
print("Final Comparative Analysis:")
print("=" * 35)

# Final training statistics
ql_final_reward = np.mean(rewards_ql[-1000:])
sarsa_final_reward = np.mean(rewards_sarsa[-1000:])
ql_final_q_delta = np.mean(q_deltas_ql[-1000:])
sarsa_final_q_delta = np.mean(q_deltas_sarsa[-1000:])

print(f"\nFinal 1000 Episodes Performance:")
print(f"Q-Learning avg reward: {ql_final_reward:.3f}")
print(f"SARSA avg reward: {sarsa_final_reward:.3f}")
print(f"\nConvergence Metrics (Final 1000 Episodes):")
print(f"Q-Learning Q-delta: {ql_final_q_delta:.6f}")
print(f"SARSA Q-delta: {sarsa_final_q_delta:.6f}")

# Close environment
env.close()