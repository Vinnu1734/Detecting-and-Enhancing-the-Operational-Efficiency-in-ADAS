import cv2
import torch
import numpy as np
import cvzone
import threading
from ultralytics import YOLO
from playsound import playsound

class AdasPipeline:
    """Encapsulates the entire ADAS vision processing pipeline."""

    def __init__(self, input_source, output_path):
        # --- Constants and Configuration ---
        self.INPUT_SOURCE = input_source
        self.OUTPUT_PATH = output_path
        self.FRAME_WIDTH = 640
        self.FRAME_HEIGHT = 640

        # --- Confidence and Other Constants ---
        self.CONF_THRESHOLD = 0.40
        self.POTHOLE_CONF_THRESHOLD = 0.5
        self.IOU_THRESHOLD = 0.5
        
        self.KNOWN_WIDTHS_METERS = {
            'car': 1.8, 'truck': 2.5, 'bus': 2.6,
            'motorcycle': 0.8, 'person': 0.5 
        }
        self.FOCAL_LENGTH_PIXELS = 300
        self.UNSAFE_DISTANCE_M = 12.0
        self.CRITICAL_DISTANCE_M = 6.0
        
        # --- Audio Alert State ---
        self.alert_state = 'safe' # can be 'safe', 'unsafe', or 'critical'
        
        # --- Model Loading ---
        print("Loading models...")
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")

        self.weather_classes = ['normal', 'fog', 'rain', 'snow']
        try:
            self.yolo_models = {
                'normal': YOLO('models/YOLO_normal.pt'), 'fog': YOLO('models/YOLO_fog.pt'),
                'rain': YOLO('models/YOLO_rain.pt'), 'snow': YOLO('models/YOLO_snow.pt')
            }
            self.pothole_detector = YOLO('models/pothole_detector.pt')
            print("All detection models loaded successfully.")
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Model file not found: {e}. Please ensure all models are in the 'models' folder.")
        
        # --- Video I/O ---
        self.cap = cv2.VideoCapture(self.INPUT_SOURCE)
        if not self.cap.isOpened():
            raise IOError(f"Cannot open video source: {self.INPUT_SOURCE}")

        self.out_writer = None
        if self.OUTPUT_PATH:
            try:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                fps = int(self.cap.get(cv2.CAP_PROP_FPS)); fps = 20 if fps == 0 else fps
                self.out_writer = cv2.VideoWriter(self.OUTPUT_PATH, fourcc, fps, (self.FRAME_WIDTH, self.FRAME_HEIGHT))
            except Exception as e:
                print(f"Could not initialize video writer: {e}")
        self.frame_count = 0

    def _play_alert_sound(self, sound_file):
        """Plays a sound in a separate thread to avoid blocking the video stream."""
        try:
            # Running playsound in a daemon thread
            t = threading.Thread(target=playsound, args=(sound_file,), daemon=True)
            t.start()
        except Exception as e:
            print(f"Could not play sound {sound_file}: {e}")

    def _classify_weather(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation, value = np.mean(hsv[:, :, 1]), np.mean(hsv[:, :, 2])
        if value < 95: return 'rain', 0.80
        if saturation < 65 and value > 130: return 'snow', 0.85
        return 'normal', 0.90

    def _dehaze_clahe(self, frame):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b)); return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    def _estimate_distance(self, bbox_pixel_width, object_class):
        if bbox_pixel_width == 0: return float('inf')
        known_width = self.KNOWN_WIDTHS_METERS.get(object_class, 1.8)
        return (known_width * self.FOCAL_LENGTH_PIXELS) / bbox_pixel_width

    def _draw_hud(self, frame, weather, fps):
        hud_text = f"Weather: {weather.upper()} | FPS: {fps:.1f}"
        (w, h), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (5, 5), (15 + w, 35), (0,0,0), -1)
        cv2.putText(frame, hud_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return frame
        
    def _draw_visual_alert(self, frame, alert_level):
        if alert_level == 'critical':
            color, text, pos = (0, 0, 255), "!!! WARNING !!!", (self.FRAME_WIDTH // 2 - 150, 60)
            if (self.frame_count // 10) % 2 == 0: # Flashing effect
                cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_TRIPLEX, 1.2, color, 3)
        elif alert_level == 'unsafe':
            color, text, pos = (0, 255, 255), "CAUTION", (self.FRAME_WIDTH // 2 - 80, 60)
            cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_TRIPLEX, 1.2, color, 3)
        return frame

    def run(self):
        while self.cap.isOpened():
            ret, frame = self.cap.read();
            if not ret: break
            
            self.frame_count += 1
            frame_resized = cv2.resize(frame, (self.FRAME_WIDTH, self.FRAME_HEIGHT))
            try: fps = self.cap.get(cv2.CAP_PROP_FPS); fps = 30 if fps == 0 else fps
            except: fps = 30

            weather_condition, confidence = self._classify_weather(frame_resized)
            processed_frame = frame_resized.copy()
            if weather_condition in ['fog', 'snow']: processed_frame = self._dehaze_clahe(processed_frame)

            active_model_key = weather_condition if confidence >= 0.70 else 'normal'
            active_yolo = self.yolo_models[active_model_key]

            # --- General Object Detection ---
            results = active_yolo(processed_frame, device=self.device, classes=[0, 2, 3, 5, 7], verbose=False)
            min_distance_in_frame = float('inf')
            
            for result in results:
                for box in result.boxes:
                    conf = round(float(box.conf[0]), 2)
                    if conf < self.CONF_THRESHOLD: continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls_id, cls_name = int(box.cls[0]), active_yolo.names[int(box.cls[0])]
                    label, color = f"{cls_name} {conf}", (0, 255, 0)
                    
                    if cls_name in self.KNOWN_WIDTHS_METERS:
                        distance = self._estimate_distance(x2 - x1, cls_name)
                        dist_label = f"{distance:.1f}m"
                        if distance < min_distance_in_frame: min_distance_in_frame = distance
                        if distance < self.CRITICAL_DISTANCE_M: color, dist_label = (0, 0, 255), dist_label + " CRITICAL!"
                        elif distance < self.UNSAFE_DISTANCE_M: color, dist_label = (0, 255, 255), dist_label + " Unsafe"
                        cv2.putText(processed_frame, dist_label, (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    cv2.rectangle(processed_frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(processed_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # --- Pothole Detection ---
            pothole_results = self.pothole_detector(processed_frame, stream=True, device=self.device, conf=self.POTHOLE_CONF_THRESHOLD, verbose=False)
            for r in pothole_results:
                for box in r.boxes:
                    conf = round(float(box.conf[0]), 2)
                    if conf < self.POTHOLE_CONF_THRESHOLD: continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0]); color = (255, 0, 255)
                    cv2.rectangle(processed_frame, (x1, y1), (x2, y2), color, 3)
                    cls_id, cls_name = int(box.cls[0]), self.pothole_detector.names[int(box.cls[0])]
                    label = f"{cls_name} {conf*100:.1f}%"
                    cvzone.putTextRect(processed_frame, label, (max(0, x1), max(35, y1)), scale=0.8, thickness=2, colorT=(255,255,255), colorR=color, font=cv2.FONT_HERSHEY_PLAIN, offset=5)

            # --- Final Visualization and Audio Alerts ---
            processed_frame = self._draw_hud(processed_frame, active_model_key, fps)
            
            new_alert_state = 'safe'
            if min_distance_in_frame < self.CRITICAL_DISTANCE_M: new_alert_state = 'critical'
            elif min_distance_in_frame < self.UNSAFE_DISTANCE_M: new_alert_state = 'unsafe'
            
            if new_alert_state != self.alert_state:
                self.alert_state = new_alert_state
                if self.alert_state == 'critical': self._play_alert_sound('static/audio/long_new.mp3')
                elif self.alert_state == 'unsafe': self._play_alert_sound('static/audio/short_new.mp3')
            
            if self.alert_state != 'safe':
                processed_frame = self._draw_visual_alert(processed_frame, self.alert_state)
            
            if self.out_writer: self.out_writer.write(processed_frame)
            yield processed_frame

    def release(self):
        self.cap.release()
        if self.out_writer: self.out_writer.release()
        print("Video resources released.")
