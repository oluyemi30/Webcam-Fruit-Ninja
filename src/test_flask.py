from flask import Flask, Response
import cv2

app = Flask(__name__)

@app.route('/')
def index():
    return '<html><body><h1>Camera Test</h1><img src="/video"></body></html>'

def gen():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Can't read frame")
            break
        ret, jpeg = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')

@app.route('/video')
def video():
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    print("Test server: http://localhost:8080")
    app.run(host='0.0.0.0', port=8080)