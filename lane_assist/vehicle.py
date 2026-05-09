class Vehicle:
    """Vehicle class with physics for acceleration, braking, and lane changing"""
    
    def __init__(self, x=0, y=0, lane=1, speed=30, max_speed=60, min_speed=0):
        self.x = x
        self.y = y 
        self.lane = lane 
        self.speed = speed 
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.width = 20
        self.height = 40
        self.angle = 0
        self.direction = 0
        self.is_stable = True
        self.lane_change_progress = 0 
        self.target_lane = lane
        self.is_changing_lanes = False
        self.last_lane_change_time = 0 
        
    def update_position(self, dt=0.1, direction=0):
        """Update vehicle position based on current speed"""
        self.x += self.speed * dt
        
        self.last_lane_change_time += dt
        
        if self.is_changing_lanes:
            self.lane_change_progress += dt * 3 
            self.angle -= direction*dt * 200
            if self.lane_change_progress >= 1.0:
                self.lane_change_progress = 1.0
                self.lane = self.target_lane
                self.is_changing_lanes = False
            
            start_y = self.lane * 100 + 50
            target_y = self.target_lane * 100 + 50
            if self.lane != self.target_lane:
                start_y = self.lane * 100 + 50
                self.y = start_y + (target_y - start_y) * self.lane_change_progress
        else:
            self.angle = min(self.angle + dt*200, 0)
            self.y = self.lane * 100 + 50
    
    def accelerate(self, acceleration=3):
        """Accelerate the vehicle"""
        self.is_stable = False
        self.speed = min(self.speed + acceleration, self.max_speed)
    
    def brake(self, deceleration=4):
        """Brake the vehicle"""
        self.is_stable = False
        self.speed = max(self.speed - deceleration, self.min_speed)
    
    def change_lane(self, direction):
        """Start lane change if possible and enough time has passed"""
        if not self.is_changing_lanes:
            if direction == -1 and self.lane > 0:
                self.target_lane = self.lane - 1
                self.is_changing_lanes = True
                self.lane_change_progress = 0
                self.last_lane_change_time = 0
            elif direction == 1 and self.lane < 2:
                self.target_lane = self.lane + 1
                self.is_changing_lanes = True
                self.lane_change_progress = 0
                self.last_lane_change_time = 0
