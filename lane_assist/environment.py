import random
from vehicle import Vehicle
from config import STARTING_SPEED

class LaneAssistEnvironment:
    """3-lane highway environment with traffic cars"""
    
    def __init__(self, desired_speed=40):
        self.width = 300
        self.height = 600
        self.desired_speed = desired_speed
        
        self.controlled_car = Vehicle(x=0, y=150, lane=1, speed=STARTING_SPEED)
        self.recent_lane_changes = 0
        self.lane_change_timer = 0
        
        self.traffic_cars = []
        for lane in range(3):
            speed = random.randint(20, 55)
            x_pos = random.randint(200, 500)
            y_pos = lane * 100 + 50
            self.traffic_cars.append(Vehicle(x=x_pos, y=y_pos, lane=lane, speed=speed))
        
        # Environment params
        self.lane_width = 100
        self.road_length = 1000
        self.dt = 0.1
        
    def get_state(self):
        """Get current state for DQN"""
        state = []
        
        # Controlled car info
        state.append(self.controlled_car.lane / 2.0)
        state.append(self.controlled_car.speed / 60.0)
        state.append(1.0 if self.controlled_car.is_changing_lanes else 0.0)
        
        # Relative positions and speeds of traffic cars
        for traffic_car in self.traffic_cars:
            rel_distance = traffic_car.x - self.controlled_car.x
            normalized_distance = max(-1.0, min(1.0, rel_distance / 200.0))
            
            # Normalize lane and speed
            state.append(normalized_distance)
            state.append(traffic_car.lane / 2.0)
            state.append(traffic_car.speed / 60.0)
        
        return tuple(state)
    
    def step(self, action):
        """Execute action and return new state, reward, done"""
        old_speed = self.controlled_car.speed
        old_lane = self.controlled_car.lane
        
        # Execute action with 5 simplified actions
        if action == 0:  # Brake
            self.controlled_car.brake(3*self.dt)
            self.controlled_car.direction = 0
        elif action == 1:  # Maintain
            self.controlled_car.is_stable = True
            self.controlled_car.direction = 0
        elif action == 2:  # Accelerate
            self.controlled_car.accelerate(2.5*self.dt)
            self.controlled_car.direction = 0
        elif action == 3:  # Turn left
            self.controlled_car.change_lane(-1)
            self.controlled_car.direction = -1
        elif action == 4:  # Turn right
            self.controlled_car.change_lane(1)
            self.controlled_car.direction = 1

        # Update all vehicles
        self.controlled_car.update_position(self.dt, self.controlled_car.direction)
        
        # Update lane change tracking
        self.lane_change_timer += self.dt
        if self.lane_change_timer >= 10.0:  # Reset every 10 seconds
            self.recent_lane_changes = max(0, self.recent_lane_changes - 1)
            self.lane_change_timer = 0
        
        # Update traffic cars
        for i, car in enumerate(self.traffic_cars):
            car.x -= (self.controlled_car.speed - car.speed) * self.dt
            car.update_position(self.dt)
            
            if car.x < self.controlled_car.x - 400 or car.x > self.controlled_car.x + 600:
                # Spawn new car with random speed and position in same lane
                new_speed = random.randint(20, 55)
                new_x = self.controlled_car.x + random.randint(300, 600)
                
                new_y = car.lane * 100 + 50
                self.traffic_cars[i] = Vehicle(x=new_x, y=new_y, lane=car.lane, speed=new_speed)
        
        # Calculate reward
        reward = self.calculate_reward(action, old_speed, old_lane)
        
        # Check if episode should end (collision or time limit)
        done = self.check_collision()
        
        return self.get_state(), reward, done
    
    def calculate_reward(self, action, old_speed, old_lane):
        """Calculate reward based on performance"""
        reward = 0
        
        # Speed reward - heavily prioritize maintaining desired speed (continuous)
        speed_diff = abs(self.controlled_car.speed - self.desired_speed)
        # Smooth reward function based on speed difference
        if speed_diff <= 5:
            reward += 50 * max(0, (5-speed_diff)/5)  # Continuous reward up to 50 for perfect speed
        else:
            reward -= speed_diff * 2  # Linear penalty for large deviations

        if self.controlled_car.is_changing_lanes:
            reward -= 200

        if self.controlled_car.is_stable:
            reward += 25  # Penalty for instability due to acceleration/braking

        if speed_diff <= 0.5:
            reward += 50 # Bonus
        
        # Encourage acceleration when below target speed (continuous)
        speed_error = self.controlled_car.speed - self.desired_speed
        if speed_error < -2:
            if action == 2:  # Accelerate
                reward += 5 * min(1.0, abs(speed_error) / 5)  # Scale reward with error
        
        # Encourage braking when above target speed (continuous)
        elif speed_error > 2:
            if action == 0:  # Brake
                reward += 5 * min(1.0, speed_error / 5)  # scaling
        
        # Lane change penalty
        if self.controlled_car.lane != old_lane:
            self.recent_lane_changes += 1
            base_penalty = 20
            frequency_penalty = self.recent_lane_changes * 5
            reward -= (base_penalty + frequency_penalty)
        
        # Additional penalty for changing lanes too soon
        if action in [3, 4] and self.controlled_car.last_lane_change_time < 3.0:
            reward -= 5
        
        min_distance = float('inf')
        car_in_front = None
        for car in self.traffic_cars:
            distance = car.x - self.controlled_car.x if car.x >= self.controlled_car.x else 300
            if car.lane == self.controlled_car.lane:
                car_in_front = car
                min_distance = min(min_distance, distance)
        
        # Continuous distance-based reward
        if min_distance < float('inf'):
            if min_distance < 65:
                penalty = 240 * (1 + (65 - min_distance) / 65)*(max(0, self.controlled_car.speed - car_in_front.speed))
                reward -= penalty
            elif min_distance < 150:
                penalty = (120 * (150 - min_distance) / 50)*(max(0, self.controlled_car.speed - car_in_front.speed))
                reward -= penalty
            elif min_distance > 150:
                bonus = min(10, 3 * (min_distance - 150) / 50)
                reward += bonus 
        
        # Collision penalty
        if self.check_collision():
            reward -= 20000
        
        return reward
    
    def check_collision(self):
        """Check if controlled car collided with any traffic car"""
        for car in self.traffic_cars:
            if (car.lane == self.controlled_car.lane and 
                abs(car.x - self.controlled_car.x) < 35):
                return True
        return False
    
    def reset(self):
        """Reset environment for new episode"""
        self.controlled_car = Vehicle(x=0, y=150, lane=1, speed=40)
        self.recent_lane_changes = 0  # Reset lane change tracking
        self.lane_change_timer = 0
        
        self.traffic_cars = []
        for lane in range(3):
            speed = random.randint(20, 55)
            x_pos = random.randint(200, 500) 
            y_pos = lane * 100 + 50
            self.traffic_cars.append(Vehicle(x=x_pos, y=y_pos, lane=lane, speed=speed))
        
        return self.get_state()
    
    def set_desired_speed(self, speed):
        """Set the desired speed for the controlled car"""
        self.desired_speed = max(20, min(60, speed))
