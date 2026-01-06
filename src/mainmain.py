"""Flask web server for Fruit Ninja game."""
from flask import Flask, render_template, Response, jsonify
import cv2
import sys
import os
from pathlib import Path
import time

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Import after path is set
import config
from asset_utils import AssetManager
from game_objects import Fruit, Splash, spawn_fruit
from hand_tracker import HandLandmark, HandTracker
from ui_overlay import draw_centered_banner, draw_lives, draw_score_panel, draw_trail, overlay_sprite
import numpy as np
from collections import deque
from typing import Deque, List, Tuple

app = Flask(__name__)

class WebFruitNinjaApp:
    """Modified version for web streaming."""
    
    def __init__(self) -> None:
        print("🎮 Initializing Web Fruit Ninja...")
        
        import platform
        if platform.system() == 'Darwin':
            backend = cv2.CAP_AVFOUNDATION
        elif platform.system() == 'Windows':
            backend = cv2.CAP_DSHOW
        else:
            backend = cv2.CAP_V4L2
        
        self.cap = cv2.VideoCapture(config.CAMERA_INDEX, backend)
        
        if not self.cap.isOpened():
            raise RuntimeError("Camera not accessible")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
        
        print("✅ Camera initialized")
        
        self.hand_tracker = HandTracker()
        print("✅ Hand tracker ready")
        
        self.assets = AssetManager()
        print("✅ Assets loaded")
        
        self.rng = np.random.default_rng()
        self.fruits: List[Fruit] = []
        self.splashes: List[Splash] = []
        self.finger_history: Deque[Tuple[int, int, float]] = deque(maxlen=config.TRAIL_HISTORY)
        
        self.last_frame_time = time.perf_counter()
        self.last_spawn_time = self.last_frame_time
        
        self.score = 0
        self.best_score = 0
        self.combo = 1.0
        self.combo_chain = 0
        self.last_slice_time = 0.0
        self.lives = config.STARTING_LIVES
        self.game_over = False
        self.popups = []
    
    def reset_state(self) -> None:
        """Reset game to initial state."""
        self.fruits.clear()
        self.splashes.clear()
        self.finger_history.clear()
        self.score = 0
        self.combo = 1.0
        self.combo_chain = 0
        self.last_slice_time = 0.0
        self.lives = config.STARTING_LIVES
        self.game_over = False
        self.last_spawn_time = time.perf_counter()
        self.popups = []
        print("🔄 Game reset")
    
    def process_frame(self, frame):
        """Process one game frame."""
        from main import FloatingText, _distance_point_to_segment
        
        now = time.perf_counter()
        dt = min(now - self.last_frame_time, 1 / 30)
        self.last_frame_time = now
        
        landmark = self.hand_tracker.locate_index_finger(frame)
        
        # Update finger path
        if landmark is None:
            self.finger_history.clear()
        else:
            x, y = landmark.point
            self.finger_history.append((x, y, now))
        
        if not self.game_over:
            # Spawn fruits
            interval = max(
                config.MIN_SPAWN_INTERVAL,
                config.INITIAL_SPAWN_INTERVAL - self.score * config.SPAWN_ACCELERATION,
            )
            while now - self.last_spawn_time >= interval:
                self.fruits.append(spawn_fruit(frame.shape[1], frame.shape[0], self.score, self.rng, now))
                self.last_spawn_time += interval
            
            # Update fruits
            for fruit in self.fruits:
                fruit.velocity[1] += config.GRAVITY * dt
                fruit.position += fruit.velocity * dt
                if fruit.sliced_at and now - fruit.sliced_at > 0.6:
                    fruit.removed = True
                if fruit.position[1] - fruit.radius > frame.shape[0] + fruit.radius:
                    fruit.removed = True
            
            self.fruits = [f for f in self.fruits if not f.removed]
            
            # Detect slices
            if len(self.finger_history) >= 2:
                history = list(self.finger_history)
                for fruit in self.fruits:
                    if fruit.sliced_at is not None:
                        continue
                    for i in range(len(history) - 1):
                        (x1, y1, t1) = history[i]
                        (x2, y2, t2) = history[i + 1]
                        dt_slice = t2 - t1
                        if dt_slice <= 0:
                            continue
                        speed = np.linalg.norm([x2 - x1, y2 - y1]) / dt_slice
                        if speed < config.SLICE_SPEED_THRESHOLD:
                            continue
                        distance = _distance_point_to_segment(
                            fruit.position,
                            np.array([x1, y1], dtype=np.float32),
                            np.array([x2, y2], dtype=np.float32),
                        )
                        if distance <= fruit.radius * 0.85:
                            self._slice_fruit(fruit, now, FloatingText)
                            break
        
        # Prune old effects
        self.splashes = [s for s in self.splashes if s.alpha(now) > 0.05]
        self.popups = [p for p in self.popups if p.alpha(now) > 0.05]
        
        # Render scene
        self._render_scene(frame, landmark, now)
        
        return frame
    
    def _slice_fruit(self, fruit, timestamp, FloatingText):
        """Handle fruit slicing."""
        fruit.mark_sliced(timestamp)
        color = (0, 255, 0) if not fruit.is_bomb() else (0, 0, 255)
        self.splashes.append(
            Splash(position=tuple(fruit.position.astype(int)), color=color, born_at=timestamp)
        )
        
        if fruit.is_bomb():
            self.popups.append(
                FloatingText("BOMB!", fruit.position.copy(), (0, 0, 255), timestamp, duration=1.2)
            )
            self.combo = 1.0
            self.combo_chain = 0
            self.lives = 0
            self.game_over = True
            return
        
        if timestamp - self.last_slice_time < config.COMBO_WINDOW:
            self.combo = min(config.MAX_COMBO, self.combo + 0.35)
            self.combo_chain += 1
        else:
            self.combo = 1.0
            self.combo_chain = 1
        
        self.last_slice_time = timestamp
        points = int(fruit.value * self.combo)
        self.score += points
        self.best_score = max(self.best_score, self.score)
        
        self.popups.append(
            FloatingText(f"+{points}", fruit.position.copy(), (255, 215, 0), timestamp)
        )
        
        if self.combo_chain >= 3:
            self.popups.append(
                FloatingText(
                    f"{self.combo_chain} FRUIT COMBO!",
                    fruit.position.copy() - np.array([0, 60]),
                    (255, 180, 80),
                    timestamp,
                    duration=1.3,
                )
            )
    
    def _render_scene(self, frame, landmark, now):
        """Render game objects."""
        for fruit in self.fruits:
            sprite = self.assets.get(fruit.sprite_name)
            scale = (fruit.radius * 2) / sprite.shape[0]
            overlay_sprite(frame, sprite, tuple(fruit.position.astype(int)), scale)
            if fruit.is_bomb():
                cv2.circle(frame, tuple(fruit.position.astype(int)), int(fruit.radius * 1.1), (0, 0, 255), 2)
        
        points = [(x, y) for x, y, _ in self.finger_history]
        draw_trail(frame, points)
        
        for splash in self.splashes:
            alpha = splash.alpha(now)
            if alpha <= 0:
                continue
            radius = int(80 * alpha + 15)
            cv2.circle(frame, splash.position, radius, splash.color, thickness=6)
        
        # Render popups
        font = cv2.FONT_HERSHEY_DUPLEX
        for popup in self.popups:
            alpha = popup.alpha(now)
            if alpha <= 0:
                continue
            color = tuple(int(channel * alpha) for channel in popup.color)
            pos = (
                int(popup.position[0]),
                int(popup.position[1] - 60 * (1 - alpha)),
            )
            cv2.putText(frame, popup.text, pos, font, 1.1, color, 2, cv2.LINE_AA)
        
        level = 1 + self.score // 40
        draw_score_panel(frame, self.score, self.best_score, level, self.combo)
        draw_lives(frame, self.lives, self.assets.get("life.png"))
        
        if landmark:
            cv2.circle(frame, landmark.point, 12, (255, 255, 255), 2)
        
        if self.game_over:
            draw_centered_banner(frame, "Game Over - Click Reset", 0.4, (0, 0, 255))

# Global game instance
game = None

@app.route('/')
def index():
    """Serve the main game page."""
    return render_template('index.html')

def generate_frames():
    """Generate video frames for streaming."""
    global game
    
    if game is None:
        game = WebFruitNinjaApp()
    
    while True:
        ret, frame = game.cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        frame = game.process_frame(frame)
        
        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    """Video streaming route."""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/reset', methods=['POST'])
def reset_game():
    """Reset the game."""
    global game
    if game:
        game.reset_state()
    return jsonify({'status': 'success'})

@app.route('/game_stats')
def game_stats():
    """Get current game statistics."""
    global game
    if game:
        return jsonify({
            'score': game.score,
            'best_score': game.best_score,
            'lives': game.lives,
            'combo': float(game.combo),
            'game_over': game.game_over
        })
    return jsonify({'error': 'Game not initialized'})

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🌐 Starting Fruit Ninja Web Server...")
    print("="*50)
    print("📱 Open your browser to: http://localhost:5000")
    print("🌍 Or from another device: http://YOUR_IP:5000")
    print("⛔ Press Ctrl+C to stop")
    print("="*50 + "\n")
    
    app.run(host='0.0.0.0', port=8080, debug=False, threaded=True)