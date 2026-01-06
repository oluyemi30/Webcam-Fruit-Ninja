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
from main import FruitNinjaApp

app = Flask(__name__)
game = None

@app.route('/')
def index():
    """Serve the main game page."""
    print("📄 Serving index page")
    return render_template('index.html')

def generate_frames():
    """Generate video frames for streaming."""
    global game
    
    try:
        if game is None:
            print("🎮 Initializing game for web streaming...")
            game = FruitNinjaApp()
            print("✅ Game initialized successfully for web")
        
        frame_count = 0
        
        while True:
            ret, frame = game.cap.read()
            if not ret:
                print("❌ Failed to read frame from camera")
                break
            
            # Process game frame
            frame = cv2.flip(frame, 1)
            now = time.perf_counter()
            dt = min(now - game.last_frame_time, 1 / 30)
            game.last_frame_time = now

            landmark = game.hand_tracker.locate_index_finger(frame)
            game._update_finger_path(landmark, now)

            if not game.game_over:
                game._spawn_if_needed(now, frame.shape[1], frame.shape[0])
                game._update_fruits(dt, now, frame.shape[1], frame.shape[0])
                game._detect_slices(now)

            game._render_scene(frame, landmark)
            
            # Debug: Print every 120 frames (every 2 seconds at 60fps)
            frame_count += 1
            if frame_count % 120 == 0:
                print(f"📹 Streaming... Score: {game.score}, Lives: {game.lives}")
            
            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ret:
                print("❌ Failed to encode frame")
                continue
            
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    except Exception as e:
        print(f"❌ Error in generate_frames: {e}")
        import traceback
        traceback.print_exc()

@app.route('/video_feed')
def video_feed():
    """Video streaming route."""
    print("📹 Video feed requested")
    try:
        return Response(generate_frames(),
                        mimetype='multipart/x-mixed-replace; boundary=frame')
    except Exception as e:
        print(f"❌ Error in video_feed: {e}")
        import traceback
        traceback.print_exc()
        return "Error streaming video", 500

@app.route('/reset', methods=['POST'])
def reset_game():
    """Reset the game."""
    global game
    if game:
        print("🔄 Resetting game...")
        game._reset_state()
        print("✅ Game reset complete")
        return jsonify({'status': 'success'})
    return jsonify({'status': 'error', 'message': 'Game not initialized'})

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

@app.route('/health')
def health():
    """Health check endpoint."""
    global game
    status = {
        'server': 'running',
        'game_initialized': game is not None,
        'camera_active': game.cap.isOpened() if game else False
    }
    print(f"🏥 Health check: {status}")
    return jsonify(status)

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🌐 Starting Fruit Ninja Web Server...")
    print("="*60)
    print("📱 Open your browser to: http://localhost:8080")
    print("🌍 Or from another device: http://YOUR_LOCAL_IP:8080")
    print("⛔ Press Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    # Check if templates folder exists
    templates_dir = Path(__file__).parent / "templates"
    if not templates_dir.exists():
        print("❌ ERROR: 'templates' folder not found!")
        print(f"   Create it at: {templates_dir}")
        print("   And place index.html inside it")
        sys.exit(1)
    
    index_file = templates_dir / "index.html"
    if not index_file.exists():
        print("❌ ERROR: 'index.html' not found in templates folder!")
        print(f"   Create it at: {index_file}")
        sys.exit(1)
    
    print("✅ Templates folder found")
    print("✅ index.html found")
    print("\n🚀 Starting server...\n")
    
    try:
        app.run(host='0.0.0.0', port=8080, debug=False, threaded=True)
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down server...")
        if game:
            game._cleanup()
        print("✅ Server stopped")
    except Exception as e:
        print(f"\n❌ Server error: {e}")
        import traceback
        traceback.print_exc()