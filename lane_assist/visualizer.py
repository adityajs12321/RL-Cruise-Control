import pygame
import time
from vehicle import Vehicle

class LaneAssistVisualizer:
    """Pygame visualization for the lane assist system"""
    
    def __init__(self, environment):
        print("DEBUG: Initializing pygame...")
        pygame.init()
        print("DEBUG: Pygame initialized successfully")
        self.env = environment
        self.width = 400
        self.height = 600
        self.screen = pygame.display.set_mode((self.width + 300, self.height))
        pygame.display.set_caption("Lane Assist DQN")
        
        # Colors
        self.BLACK = (0, 0, 0)
        self.WHITE = (255, 255, 255)
        self.BLUE = (0, 0, 255)
        self.RED = (255, 0, 0)
        self.GREEN = (0, 255, 0)
        self.YELLOW = (255, 255, 0)
        self.GRAY = (128, 128, 128)
        self.y_pos = 0
        
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 18)
        
        self.clock = pygame.time.Clock()
        self.road_offset = 0.0  # Track road animation offset
        self.start_time = time.time()  # Track time for animation
    
    def draw_road(self, car: Vehicle):
        """Draw the 3-lane road with moving lane dividers"""
        
        pygame.draw.rect(self.screen, self.GRAY, (50, 0, 300, self.height))

        self.road_offset += 50 * 0.01 * car.speed
        if self.road_offset > 40:
            self.road_offset -= 40

        for i in range(1, 3):
            x = 50 + i * 100
            for y in range(0, self.height, 40):
                pygame.draw.rect(self.screen, self.WHITE, (x-2, y + self.road_offset, 4, 20))

        # Road edges
        pygame.draw.rect(self.screen, self.WHITE, (46, 0, 4, self.height))
        pygame.draw.rect(self.screen, self.WHITE, (350, 0, 4, self.height))
    
    def draw_car(self, car, color, is_controlled=False):
        """Draw a car on the road"""

        screen_x = 50 + car.y - car.width // 2
        screen_y = 300  # Controlled car stays in center
        
        if not is_controlled:
            # Traffic cars move relative to controlled car
            relative_pos = car.x - self.env.controlled_car.x
            screen_y = 300 - relative_pos
        
        # Only draw if on screen
        if -50 <= screen_y <= self.height + 50:
            # pygame.draw.rect(self.screen, color, 
            #                (screen_x, screen_y - car.height // 2, 
            #                 car.width, car.height))

            car_surface = pygame.Surface((car.width, car.height), pygame.SRCALPHA)
            car_surface.fill(color)

            rotated_rect = pygame.transform.rotate(car_surface, car.angle)  # Negative for CCW
            rotated_rect_size = rotated_rect.get_rect(center=(screen_x + car.width // 2, screen_y))
            # new_center = (screen_x - rotated_rect_size[0] // 2, rotated_rect_size[1] // 2 + 270)

            self.screen.blit(rotated_rect, (rotated_rect_size.x, rotated_rect_size.y))
            
            # Draw car direction indicator
            if is_controlled:
                pygame.draw.circle(self.screen, self.WHITE, 
                                 (int(screen_x + car.width // 2), 
                                  int(screen_y)), 5)
    
    def draw_info(self, agent, episode, total_reward, action):
        """Draw information panel"""
        info_x = 370
        y_offset = 20
        
        # Episode info
        text = self.font.render(f"Episode: {episode}", True, self.BLACK)
        self.screen.blit(text, (info_x, y_offset))
        y_offset += 30
        
        # Reward
        text = self.font.render(f"Reward: {total_reward:.1f}", True, self.BLACK)
        self.screen.blit(text, (info_x, y_offset))
        y_offset += 30
        
        # Current action
        action_name = agent.actions.get(action, "Unknown")
        text = self.font.render(f"Action: {action_name}", True, self.BLACK)
        self.screen.blit(text, (info_x, y_offset))
        y_offset += 30
        
        # Vehicle info
        car = self.env.controlled_car
        info_lines = [
            f"Speed: {car.speed:.1f}/{self.env.desired_speed:.1f} mph",
            f"Lane: {car.lane + 1}",
            f"Changing: {'Yes' if car.is_changing_lanes else 'No'}",
            f"Lane Change CD: {max(0, 3.0 - car.last_lane_change_time):.1f}s",
            f"Recent Changes: {self.env.recent_lane_changes}",
        ]
        
        for line in info_lines:
            text = self.small_font.render(line, True, self.BLACK)
            self.screen.blit(text, (info_x, y_offset))
            y_offset += 22
        
        # Epsilon
        text = self.small_font.render(f"Epsilon: {agent.epsilon:.3f}", True, self.BLACK)
        self.screen.blit(text, (info_x, y_offset))
        y_offset += 25
        
        text = self.small_font.render(f"Road Offset: {self.road_offset:.1f}", True, self.BLACK)
        self.screen.blit(text, (info_x, y_offset))
        y_offset += 40
        
        # Traffic info
        y_offset += 20
        text = self.small_font.render("Traffic Cars:", True, self.BLACK)
        self.screen.blit(text, (info_x, y_offset))
        y_offset += 20
        
        for i, car in enumerate(self.env.traffic_cars):
            distance = car.x - self.env.controlled_car.x
            info = f"L{car.lane+1}: {distance:+.0f}m @{car.speed:.0f}mph"
            color = [self.RED, self.GREEN, self.YELLOW][car.lane]
            text = self.small_font.render(info, True, color)
            self.screen.blit(text, (info_x, y_offset))
            y_offset += 18
        
        # Controls
        y_offset += 20
        controls = [
            "Controls:",
            "↑/↓: Desired Speed",
            "R: Reset",
            "S: Save Model",
            "L: Load Model",
            "Q: Quit"
        ]
        
        for control in controls:
            text = self.small_font.render(control, True, self.BLACK)
            self.screen.blit(text, (info_x, y_offset))
            y_offset += 20
    
    def render(self, agent, episode, total_reward, action):
        """Render the current state"""
        self.screen.fill(self.WHITE)
        
        # Draw road
        self.draw_road(self.env.controlled_car)
        
        # Draw cars
        self.draw_car(self.env.controlled_car, self.BLUE, True)
        
        for i, car in enumerate(self.env.traffic_cars):
            colors = [self.RED, self.GREEN, self.YELLOW]
            self.draw_car(car, colors[i], False)
        
        # Draw info panel
        self.draw_info(agent, episode, total_reward, action)
        
        pygame.display.flip()
        self.clock.tick(30)  # 30 FPS