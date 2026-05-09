import pygame
import numpy as np
import matplotlib.pyplot as plt
from environment import LaneAssistEnvironment
from dqn_agent import DQNAgent
from visualizer import LaneAssistVisualizer
from config import DESIRED_SPEED, MAX_EPISODES

def main():
    """Main training loop with visualization"""
    print("DEBUG: Starting main function...")
    # Initialize environment and agent
    print("DEBUG: Initializing environment...")
    env = LaneAssistEnvironment(desired_speed=DESIRED_SPEED)
    print("DEBUG: Environment initialized successfully")
    
    # Get state size by checking a sample state
    sample_state = env.get_state()
    state_size = len(sample_state)
    
    print("DEBUG: Initializing agent...")
    agent = DQNAgent(state_size=state_size, epsilon_decay=0.9999)
    print("DEBUG: Agent initialized successfully")
    print("DEBUG: Initializing visualizer...")
    visualizer = LaneAssistVisualizer(env)
    print("DEBUG: Visualizer initialized successfully")
    
    episodes = MAX_EPISODES
    max_steps = 1000
    
    episode_rewards = []
    recent_rewards = []
    
    print("Starting Lane Assist DQN Training")
    print("Press R to reset, S to save, L to load, Q to quit")
    print("DEBUG: Entering main training loop...")
    
    try:
        for episode in range(episodes):
            print(f"DEBUG: Starting episode {episode}...")
            state = env.reset()
            total_reward = 0
            action = 2
            
            for step in range(max_steps):
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        return
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_UP:
                            env.set_desired_speed(env.desired_speed + 5)
                        elif event.key == pygame.K_DOWN:
                            env.set_desired_speed(env.desired_speed - 5)
                        elif event.key == pygame.K_r:
                            state = env.reset()
                            total_reward = 0
                        elif event.key == pygame.K_s:
                            agent.save_policy('lane_assist_dqn_model.pth')
                            print("DQN model saved!")
                        elif event.key == pygame.K_l:
                            if agent.load_policy('lane_assist_dqn_model.pth'):
                                print("DQN model loaded!")
                            else:
                                print("No saved DQN model found!")
                        elif event.key == pygame.K_q:
                            pygame.quit()
                            return
                
                action = agent.choose_action(state)
                next_state, reward, done = env.step(action)
                
                agent.update(state, action, reward, next_state, done)
                
                state = next_state
                total_reward += reward
                
                visualizer.render(agent, episode, total_reward, action)
                
                if done:
                    break
            
            episode_rewards.append(total_reward)
            recent_rewards.append(total_reward)
            if len(recent_rewards) > 100:
                recent_rewards.pop(0)
            
            if episode % 50 == 0:
                avg_reward = np.mean(recent_rewards) if recent_rewards else 0
                print(f"Episode {episode}, Avg Reward: {avg_reward:.2f}, Epsilon: {agent.epsilon:.3f}")
                
                agent.save_policy('lane_assist_dqn_model.pth')
    
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    
    finally:
        # Save final model
        agent.save_policy('lane_assist_dqn_model.pth')
        pygame.quit()
        
        # Plot training progress
        plt.figure(figsize=(10, 6))
        plt.plot(episode_rewards)
        plt.title('Lane Assist DQN Training Progress')
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.grid(True)
        plt.savefig('lane_assist_training_progress.png')
        plt.show()
        
        print(f"\nTraining completed! DQN model saved as 'lane_assist_dqn_model.pth'")
        print(f"Training progress plot saved as 'lane_assist_training_progress.png'")

if __name__ == "__main__":
    main()