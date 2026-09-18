#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool
import cv2
import threading
import time
from flask import Flask, Response
import numpy as np

try:
    import mediapipe as mp
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path='/home/zane/hand_landmarker.task'),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2)
    
    # Initialize globally so it's ready
    landmarker = HandLandmarker.create_from_options(options)
    HAS_MEDIAPIPE = True
except Exception as e:
    print(f"MediaPipe load error: {e}")
    HAS_MEDIAPIPE = False

app = Flask(__name__)
latest_frame = None

@app.route('/')
def index():
    return """
    <html>
      <head>
        <title>Rover Camera Stream</title>
        <style>
          body { background-color: #222; color: #fff; font-family: sans-serif; text-align: center; }
          img { border: 4px solid #444; border-radius: 8px; max-width: 90%; margin-top: 20px; }
        </style>
      </head>
      <body>
        <h2>Live Pi Camera Stream (Hand Detection)</h2>
        <img src='/video_feed' />
      </body>
    </html>
    """

def generate_frames():
    global latest_frame
    while True:
        if latest_frame is not None:
            ret, buffer = cv2.imencode('.jpg', latest_frame)
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.03)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

class ImageProcessingNode(Node):
    def __init__(self):
        super().__init__('image_processing_node')
        self.camera = cv2.VideoCapture(0)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        
        self.timer = self.create_timer(1.0 / 30.0, self.timer_callback)
        self.hand_pub = self.create_publisher(Bool, '/hand_detected', 10)
        self.get_logger().info('Image processing node started. Streaming on http://0.0.0.0:5000')
        if HAS_MEDIAPIPE:
            self.get_logger().info('MediaPipe Hand Detection ENABLED.')
        else:
            self.get_logger().warn('MediaPipe not loaded, running without hand detection.')
            
        threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False), daemon=True).start()


    def timer_callback(self):
        global latest_frame
        
        # Reconnect logic if camera dropped
        if not self.camera.isOpened():
            self.camera.release()
            self.camera = cv2.VideoCapture(0)
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
            time.sleep(0.5)
            
        ret, frame = self.camera.read()
        if not hasattr(self, 'frame_count'):
            self.frame_count = 0
            self.last_hand_msg = Bool()
            self.last_hand_msg.data = False
            self.last_landmarks = None
            
        if ret:
            self.frame_count += 1
            if HAS_MEDIAPIPE and self.frame_count % 3 == 0:  # Only run AI every 3rd frame (10 FPS)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                
                try:
                    result = landmarker.detect(mp_image)
                    self.last_hand_msg.data = False
                    self.last_landmarks = None
                    if result.hand_landmarks:
                        self.last_hand_msg.data = True
                        self.last_landmarks = result.hand_landmarks
                except Exception as e:
                    self.get_logger().error(f"Detection error: {e}")
                    
            # Always publish the last known status so safety loop is updated
            if hasattr(self, 'last_hand_msg'):
                self.hand_pub.publish(self.last_hand_msg)
                
            # Draw the last known landmarks to keep the stream smooth
            if HAS_MEDIAPIPE and hasattr(self, 'last_landmarks') and self.last_landmarks:
                for hand_landmarks in self.last_landmarks:
                    mp.tasks.vision.drawing_utils.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS,
                    )
                    
            latest_frame = frame
        else:
            self.get_logger().warn('Failed to read from camera. USB power drop?')
            self.camera.release() # Force reconnect next tick


def main(args=None):
    rclpy.init(args=args)
    node = ImageProcessingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.camera.release()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
